"""Small CLI for creating CARIS login users."""

from __future__ import annotations

import argparse
import getpass
from pathlib import Path
import sys

from psycopg.errors import UniqueViolation


if __package__ in {None, ""}:
	sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.auth import AuthError, UserRole, create_user
from backend.rag import initialize_observability_schema


def main(argv: list[str] | None = None) -> int:
	import _env  # noqa: F401

	parser = _build_parser()
	args = parser.parse_args(argv)
	role: UserRole = "admin" if args.command == "create-admin" else args.role
	password = _prompt_password()
	initialize_observability_schema()
	try:
		user = create_user(args.username, password, role)
	except UniqueViolation:
		print(f"Username already exists: {args.username}", file=sys.stderr)
		return 1
	except AuthError as exc:
		print(str(exc), file=sys.stderr)
		return 1
	print(f"Created {user.role} user {user.username} ({user.user_id})")
	return 0


def _build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Manage CARIS login users.")
	subparsers = parser.add_subparsers(dest="command", required=True)

	admin_parser = subparsers.add_parser("create-admin", help="Create an admin user.")
	admin_parser.add_argument("username")

	user_parser = subparsers.add_parser("create-user", help="Create a login user.")
	user_parser.add_argument("username")
	user_parser.add_argument("--role", choices=["user", "admin"], default="user")
	return parser


def _prompt_password() -> str:
	password = getpass.getpass("Password: ")
	confirm = getpass.getpass("Confirm password: ")
	if password != confirm:
		raise SystemExit("Passwords do not match.")
	if not password:
		raise SystemExit("Password must not be empty.")
	return password


if __name__ == "__main__":
	raise SystemExit(main())
