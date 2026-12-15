"""Auth service: password login, refresh rotation, Principal resolution.

The deployment picks an auth mode (``AUTH_MODE``): ``disabled`` (local
dev only), ``local`` (Argon2 users in the app DB), ``oidc`` (federated
IdP via JWKS, users provisioned/linked just-in-time), ``api_key``
(service clients only), or ``hybrid`` (local + oidc). Resolution per
request in every non-disabled mode:
1. ``Authorization: Bearer <access JWT>`` — human users
2. ``X-API-Key: rag_…`` — service clients, hashed at rest, scoped
3. neither → unauthorized

When auth is disabled the anonymous principal (full scopes) preserves the
pre-auth local-dev behaviour exactly; no DB access happens on that path.
"""

import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Set

from .passwords import hash_password, needs_rehash, verify_password
from .store import ROLE_SCOPES, AppDbStore, UserRecord, hash_token
from .tokens import create_access_token, verify_access_token


@dataclass(frozen=True)
class Principal:
    user_id: Optional[str]
    email: Optional[str]
    tenant_id: Optional[str]
    tenant_slug: Optional[str]
    roles: List[str] = field(default_factory=list)
    scopes: Set[str] = field(default_factory=set)
    auth_type: str = "anonymous"

    @classmethod
    def anonymous(cls) -> "Principal":
        return cls(
            user_id=None,
            email=None,
            tenant_id=None,
            tenant_slug=None,
            roles=[],
            scopes={"*"},
            auth_type="anonymous",
        )


class AuthService:
    def __init__(self, settings: Any, oidc_verifier: Any = None) -> None:
        self.settings = settings
        self.store = AppDbStore(settings.app_db_file)
        self.store.init_db()
        self._oidc_verifier = oidc_verifier

    @property
    def auth_mode(self) -> str:
        return getattr(self.settings, "auth_mode", "disabled")

    def _oidc(self) -> Any:
        if self._oidc_verifier is None:
            from .oidc import OidcVerifier

            self._oidc_verifier = OidcVerifier(
                self.settings.oidc_issuer_url,
                self.settings.oidc_audience,
                jwks_uri=getattr(self.settings, "oidc_jwks_uri", None),
            )
        return self._oidc_verifier

    # -- password login / refresh -------------------------------------------

    def _issue_pair(self, user: UserRecord) -> Dict[str, Any]:
        access = create_access_token(
            user.id,
            self.settings.auth_jwt_secret,
            expires_minutes=self.settings.auth_access_token_minutes,
        )
        refresh_raw = secrets.token_urlsafe(48)
        expires_at = (
            datetime.now(timezone.utc) + timedelta(days=self.settings.auth_refresh_token_days)
        ).isoformat()
        self.store.create_refresh_session(user.id, hash_token(refresh_raw), expires_at)
        return {
            "access_token": access,
            "refresh_token": refresh_raw,
            "token_type": "bearer",  # nosec B105 - OAuth token_type literal, not a credential
            "expires_in": self.settings.auth_access_token_minutes * 60,
            "user_id": user.id,
        }

    def issue_session(self, user: UserRecord) -> Dict[str, Any]:
        """Mint an access+refresh pair for an already-authenticated user.

        Public issuance path for embedding applications that run their own
        login UI or OIDC callback and provision/link users via the store:
        they verify credentials externally, then call this to obtain the
        kernel session pair. Password login remains the in-kernel path;
        this method never checks credentials and must only be called
        after external authentication succeeded. Kernel-issued JWTs are
        only accepted in local/hybrid modes, so issuance is restricted
        to those modes (mirroring password login).
        """
        if self.auth_mode not in ("local", "hybrid"):
            raise ValueError("Session issuance is disabled for this deployment's auth mode.")
        if not user.is_active:
            raise ValueError("Cannot issue a session for an inactive user.")
        pair = self._issue_pair(user)
        self.store.audit("auth.session_issued", user_id=user.id)
        return pair

    def authenticate_password(self, email: str, password: str) -> Dict[str, Any]:
        if self.auth_mode not in ("local", "hybrid"):
            raise ValueError("Password login is disabled for this deployment's auth mode.")
        user = self.store.get_user_by_email(email)
        if (
            user is None
            or not user.is_active
            or user.auth_provider != "local"
            or not user.password_hash
            or not verify_password(password, user.password_hash)
        ):
            raise ValueError("Invalid email or password.")
        if needs_rehash(user.password_hash):
            self.store.update_password_hash(user.id, hash_password(password))
        pair = self._issue_pair(user)
        self.store.audit("auth.login", user_id=user.id)
        return pair

    def refresh(self, presented_refresh_token: str) -> Dict[str, Any]:
        if self.auth_mode not in ("local", "hybrid"):
            raise ValueError("Password login is disabled for this deployment's auth mode.")
        session = self.store.get_refresh_session(hash_token(presented_refresh_token))
        if (
            session is None
            or session["revoked_at"] is not None
            or datetime.fromisoformat(session["expires_at"]) <= datetime.now(timezone.utc)
        ):
            raise ValueError("Invalid refresh token.")
        user = self.store.get_user_by_id(session["user_id"])
        if user is None or not user.is_active:
            raise ValueError("Invalid refresh token.")
        self.store.revoke_refresh_session(session["id"])  # rotation: old token dies
        pair = self._issue_pair(user)
        self.store.audit("auth.refresh", user_id=user.id)
        return pair

    def logout(self, presented_refresh_token: str) -> None:
        session = self.store.get_refresh_session(hash_token(presented_refresh_token))
        if session is not None:
            self.store.revoke_refresh_session(session["id"])
            self.store.audit("auth.logout", user_id=session["user_id"])

    # -- principal resolution -------------------------------------------------

    def _principal_for_user(self, user: UserRecord, tenant_header: Optional[str]) -> Principal:
        memberships = self.store.list_memberships(user.id)
        if tenant_header:
            match = next((m for m in memberships if m.tenant_slug == tenant_header), None)
            if match is None:
                raise PermissionError("User is not a member of the requested tenant.")
            return Principal(
                user_id=user.id,
                email=user.email,
                tenant_id=match.tenant_id,
                tenant_slug=match.tenant_slug,
                roles=[match.role],
                scopes=set(ROLE_SCOPES.get(match.role, set())),
                auth_type="jwt",
            )
        if len(memberships) == 1:
            only = memberships[0]
            return Principal(
                user_id=user.id,
                email=user.email,
                tenant_id=only.tenant_id,
                tenant_slug=only.tenant_slug,
                roles=[only.role],
                scopes=set(ROLE_SCOPES.get(only.role, set())),
                auth_type="jwt",
            )
        return Principal(
            user_id=user.id,
            email=user.email,
            tenant_id=None,
            tenant_slug=None,
            roles=sorted({m.role for m in memberships}),
            scopes=set().union(*(ROLE_SCOPES.get(m.role, set()) for m in memberships))
            if memberships
            else set(),
            auth_type="jwt",
        )

    def _principal_for_oidc_claims(
        self, claims: Dict[str, Any], tenant_header: Optional[str]
    ) -> Principal:
        subject = str(claims["sub"])
        user = self.store.get_user_by_external("oidc", subject)
        if user is None:
            email = claims.get("email")
            if (
                email
                and self.settings.oidc_require_email_verified
                and claims.get("email_verified") not in (True, "true")
            ):
                # The email claim would be trusted for account linking or
                # JIT provisioning; refuse unless the IdP verified it.
                # Already-linked subjects (user found above) never reach
                # this branch, so they are unaffected.
                raise ValueError("OIDC email claim is not verified.")
            existing = self.store.get_user_by_email(str(email)) if email else None
            if existing is not None and existing.external_subject in (None, subject):
                self.store.set_external_subject(existing.id, "oidc", subject)
                user = self.store.get_user_by_id(existing.id)
            elif existing is None:
                user = self.store.create_user(
                    str(email) if email else f"{subject}@oidc.local",
                    None,
                    display_name=claims.get("name"),
                    auth_provider="oidc",
                    external_subject=subject,
                )
        if user is None or not user.is_active:
            raise ValueError("Invalid token.")
        principal = self._principal_for_user(user, tenant_header)
        from dataclasses import replace as _replace

        return _replace(principal, auth_type="oidc")

    def principal_from_bearer(self, token: str, tenant_header: Optional[str] = None) -> Principal:
        mode = self.auth_mode
        if mode in ("local", "hybrid"):
            try:
                claims = verify_access_token(token, self.settings.auth_jwt_secret)
                user = self.store.get_user_by_id(str(claims["sub"]))
                if user is None or not user.is_active:
                    raise ValueError("Invalid token.")
                return self._principal_for_user(user, tenant_header)
            except ValueError:
                if mode == "local":
                    raise
        if mode in ("oidc", "hybrid"):
            claims = self._oidc().verify(token)
            return self._principal_for_oidc_claims(claims, tenant_header)
        raise ValueError("Bearer tokens are not accepted in this deployment's auth mode.")

    def principal_from_api_key(
        self, raw_key: str, tenant_header: Optional[str] = None
    ) -> Principal:
        record = self.store.get_api_key_by_hash(hash_token(raw_key))
        if record is None or record.revoked_at is not None:
            raise ValueError("Invalid API key.")
        if record.expires_at and datetime.fromisoformat(record.expires_at) <= datetime.now(
            timezone.utc
        ):
            raise ValueError("API key expired.")
        if tenant_header and tenant_header != record.tenant_id:
            # Tenant header may carry slug or id; compare against slug via store.
            tenant = self.store.get_tenant_by_slug(tenant_header)
            if tenant is None or tenant.id != record.tenant_id:
                raise PermissionError("API key is not scoped to the requested tenant.")
        self.store.touch_api_key(record.id)
        return Principal(
            user_id=None,
            email=None,
            tenant_id=record.tenant_id,
            tenant_slug=None,
            roles=[],
            scopes=set(record.scopes),
            auth_type="api_key",
        )

    def resolve_principal(
        self, headers: Mapping[str, str], tenant_header: Optional[str] = None
    ) -> Principal:
        if self.auth_mode == "disabled":
            return Principal.anonymous()
        authorization = headers.get("authorization", headers.get("Authorization", ""))
        if authorization.lower().startswith("bearer "):
            return self.principal_from_bearer(authorization[7:].strip(), tenant_header)
        api_key = headers.get("x-api-key", headers.get("X-API-Key", ""))
        if api_key:
            return self.principal_from_api_key(api_key, tenant_header)
        raise ValueError("Authentication required.")
