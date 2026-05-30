from types import SimpleNamespace
import sys

import pytest
from psycopg.errors import UniqueViolation

import backend.users_cli as users_cli
from backend.auth import AuthInputError


def test_users_cli_parser_supports_admin_and_user_commands() -> None:
	parser = users_cli._build_parser()

	admin_args = parser.parse_args(["create-admin", "admin_user"])
	user_args = parser.parse_args(["create-user", "patient_user", "--role", "admin"])

	assert admin_args.command == "create-admin"
	assert admin_args.username == "admin_user"
	assert user_args.command == "create-user"
	assert user_args.username == "patient_user"
	assert user_args.role == "admin"


def test_prompt_password_returns_confirmed_password(monkeypatch) -> None:
	responses = iter(["correct horse battery staple", "correct horse battery staple"])
	monkeypatch.setattr(users_cli.getpass, "getpass", lambda _prompt: next(responses))

	assert users_cli._prompt_password() == "correct horse battery staple"


@pytest.mark.parametrize(
	"responses, expected_message",
	[
		(("first password", "second password"), "Passwords do not match"),
		(("", ""), "Password must not be empty"),
	],
)
def test_prompt_password_rejects_invalid_confirmation(
	monkeypatch,
	responses,
	expected_message,
) -> None:
	response_iter = iter(responses)
	monkeypatch.setattr(users_cli.getpass, "getpass", lambda _prompt: next(response_iter))

	with pytest.raises(SystemExit, match=expected_message):
		users_cli._prompt_password()


def test_users_cli_main_creates_user(monkeypatch, capsys) -> None:
	events = []
	created_user = SimpleNamespace(
		role="admin",
		username="admin_user",
		user_id="a" * 64,
	)
	monkeypatch.setitem(sys.modules, "_env", SimpleNamespace())
	monkeypatch.setattr(users_cli, "_prompt_password", lambda: "secret password")
	monkeypatch.setattr(
		users_cli,
		"initialize_observability_schema",
		lambda: events.append("schema"),
	)

	def fake_create_user(username, password, role):
		events.append((username, password, role))
		return created_user

	monkeypatch.setattr(users_cli, "create_user", fake_create_user)

	assert users_cli.main(["create-admin", "admin_user"]) == 0

	out = capsys.readouterr()
	assert events == [
		"schema",
		("admin_user", "secret password", "admin"),
	]
	assert "Created admin user admin_user" in out.out
	assert "a" * 64 in out.out


@pytest.mark.parametrize(
	"exception, expected_stderr",
	[
		(UniqueViolation("duplicate"), "Username already exists: patient"),
		(AuthInputError("invalid user"), "invalid user"),
	],
)
def test_users_cli_main_reports_create_failures(
	monkeypatch,
	capsys,
	exception,
	expected_stderr,
) -> None:
	monkeypatch.setitem(sys.modules, "_env", SimpleNamespace())
	monkeypatch.setattr(users_cli, "_prompt_password", lambda: "secret password")
	monkeypatch.setattr(users_cli, "initialize_observability_schema", lambda: None)
	monkeypatch.setattr(
		users_cli,
		"create_user",
		lambda *_args, **_kwargs: (_ for _ in ()).throw(exception),
	)

	assert users_cli.main(["create-user", "patient"]) == 1

	err = capsys.readouterr().err
	assert expected_stderr in err
