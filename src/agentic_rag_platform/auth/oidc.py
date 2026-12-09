"""OIDC token verification for federated auth modes (oidc/hybrid).

Verifies RS256 access tokens issued by the client's IdP against its
JWKS endpoint. Discovery (issuer → jwks_uri) is fetched lazily once and
cached; an explicit ``OIDC_JWKS_URI`` skips discovery. No user
provisioning happens here — AuthService maps verified claims to app-DB
users/memberships.
"""

from typing import Any, Dict, Optional


class OidcVerifier:
    def __init__(
        self,
        issuer_url: str,
        audience: str,
        *,
        jwks_uri: Optional[str] = None,
    ) -> None:
        self._issuer_url = issuer_url.rstrip("/")
        self._audience = audience
        self._jwks_uri = jwks_uri
        self._expected_issuer = self._issuer_url
        self._jwk_client: Any = None

    def _client(self) -> Any:
        if self._jwk_client is None:
            if self._jwks_uri is None:
                import httpx

                discovery = httpx.get(
                    f"{self._issuer_url}/.well-known/openid-configuration", timeout=10.0
                )
                discovery.raise_for_status()
                document = discovery.json()
                self._jwks_uri = document["jwks_uri"]
                self._expected_issuer = str(document.get("issuer", self._issuer_url)).rstrip("/")
            from jwt import PyJWKClient

            self._jwk_client = PyJWKClient(self._jwks_uri)
        return self._jwk_client

    def verify(self, token: str) -> Dict[str, Any]:
        import jwt
        from jwt.exceptions import InvalidTokenError

        client = self._client()
        signing_key = client.get_signing_key_from_jwt(token)
        try:
            return jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],
                audience=self._audience,
                issuer=self._expected_issuer,
                options={"require": ["exp", "iat", "sub"]},
            )
        except InvalidTokenError as error:
            raise ValueError("Invalid token.") from error
