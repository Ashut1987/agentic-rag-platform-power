"""Provisioning CLI for local auth (agentic-rag-auth).

    agentic-rag-auth create-tenant --slug acme --name "Acme Corp"
    agentic-rag-auth create-user --email a@acme.test --tenant-slug acme --role owner
    agentic-rag-auth create-api-key --tenant-slug acme --name ci --scopes tasks:create,tasks:read
    agentic-rag-auth list-tenants
    agentic-rag-auth list-users

Raw API keys are printed exactly once at creation; only their hashes are
stored. Passwords are Argon2id-hashed and never printed.
"""

import argparse
import getpass

from dotenv import load_dotenv

from ..config import load_settings
from .passwords import hash_password
from .store import AppDbStore

load_dotenv()


def _store() -> AppDbStore:
    store = AppDbStore(load_settings().app_db_file)
    store.init_db()
    return store


def main() -> None:
    parser = argparse.ArgumentParser(description="Provision local auth tenants, users, API keys.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tenant = sub.add_parser("create-tenant")
    p_tenant.add_argument("--slug", required=True)
    p_tenant.add_argument("--name", required=True)
    p_tenant.add_argument(
        "--stake-preset",
        default=None,
        choices=["private-pilot", "regulated-enterprise"],
        help="StakeProfile preset persisted on the tenant (Milestone 8 #1)",
    )
    p_tenant.add_argument(
        "--classification",
        default=None,
        choices=["public", "internal", "confidential", "restricted"],
    )
    p_tenant.add_argument(
        "--retention-days",
        type=int,
        default=None,
        help="Per-tenant terminal-payload retention override (default: deployment global)",
    )

    p_user = sub.add_parser("create-user")
    p_user.add_argument("--email", required=True)
    p_user.add_argument("--password", default=None, help="Omit to be prompted securely")
    p_user.add_argument("--name", default=None)
    p_user.add_argument("--tenant-slug", required=True)
    p_user.add_argument(
        "--role",
        default="owner",
        choices=["owner", "admin", "ingestor", "reader", "monitor"],
    )

    p_key = sub.add_parser("create-api-key")
    p_key.add_argument("--tenant-slug", required=True)
    p_key.add_argument("--name", required=True)
    p_key.add_argument("--scopes", default="tasks:create,tasks:read")
    p_key.add_argument("--expires-days", type=int, default=None)

    sub.add_parser("list-tenants")
    sub.add_parser("list-users")

    args = parser.parse_args()
    store = _store()

    if args.command == "create-tenant":
        tenant = store.create_tenant(
            args.slug,
            args.name,
            stake_profile=args.stake_preset,
            data_classification=args.classification,
            retention_days=args.retention_days,
        )
        extras = []
        if tenant.stake_profile:
            extras.append(f"stake={tenant.stake_profile}")
        if tenant.data_classification:
            extras.append(f"classification={tenant.data_classification}")
        if tenant.retention_days is not None:
            extras.append(f"retention_days={tenant.retention_days}")
        suffix = f" ({', '.join(extras)})" if extras else ""
        print(f"tenant id={tenant.id} slug={tenant.slug} name={tenant.name}{suffix}")
    elif args.command == "create-user":
        tenant = store.get_tenant_by_slug(args.tenant_slug)
        if tenant is None:
            parser.error(f"Unknown tenant slug: {args.tenant_slug}")
        password = args.password or getpass.getpass("Password: ")
        user = store.create_user(args.email, hash_password(password), display_name=args.name)
        store.set_membership(user.id, tenant.id, args.role)
        print(f"user id={user.id} email={user.email} tenant={tenant.slug} role={args.role}")
    elif args.command == "create-api-key":
        tenant = store.get_tenant_by_slug(args.tenant_slug)
        if tenant is None:
            parser.error(f"Unknown tenant slug: {args.tenant_slug}")
        expires_at = None
        if args.expires_days:
            from datetime import datetime, timedelta, timezone

            expires_at = (
                datetime.now(timezone.utc) + timedelta(days=args.expires_days)
            ).isoformat()
        scopes = [scope.strip() for scope in args.scopes.split(",") if scope.strip()]
        record, raw_key = store.create_api_key(tenant.id, args.name, scopes, expires_at)
        print(f"api_key id={record.id} tenant={tenant.slug} scopes={','.join(scopes)}")
        print(f"raw_key (shown once): {raw_key}")
    elif args.command == "list-tenants":
        with store._connect() as conn:  # noqa: SLF001 - CLI introspection
            for row in conn.execute("SELECT slug, name FROM tenants ORDER BY slug").fetchall():
                print(f"{row['slug']}\t{row['name']}")
    elif args.command == "list-users":
        with store._connect() as conn:  # noqa: SLF001 - CLI introspection
            rows = conn.execute(
                "SELECT u.email, u.auth_provider, t.slug AS tenant_slug, m.role"
                " FROM users u LEFT JOIN memberships m ON m.user_id = u.id"
                " LEFT JOIN tenants t ON t.id = m.tenant_id ORDER BY u.email"
            ).fetchall()
            for row in rows:
                print(
                    f"{row['email']}\tprovider={row['auth_provider']}"
                    f"\ttenant={row['tenant_slug']}\trole={row['role']}"
                )


if __name__ == "__main__":
    main()
