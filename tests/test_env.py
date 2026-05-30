import importlib
import os
import shutil
import sys
from pathlib import Path

import pytest

_ENV_TEST_DIR = Path(__file__).resolve().parent / "_env_tmp"


def _import_fresh_env_module():
	sys.modules.pop("_env", None)
	try:
		return importlib.import_module("_env")
	finally:
		sys.modules.pop("_env", None)


@pytest.fixture()
def env_test_dir():
	if _ENV_TEST_DIR.exists():
		shutil.rmtree(_ENV_TEST_DIR)
	_ENV_TEST_DIR.mkdir()
	try:
		yield _ENV_TEST_DIR
	finally:
		env_dir = _ENV_TEST_DIR.resolve()
		cwd = Path.cwd().resolve()
		if cwd == env_dir or env_dir in cwd.parents:
			os.chdir(env_dir.parent)
		shutil.rmtree(_ENV_TEST_DIR, ignore_errors=True)


def test_env_import_accepts_environment_without_dotenv(monkeypatch, env_test_dir) -> None:
	monkeypatch.chdir(env_test_dir)
	(env_test_dir / ".env.example").write_text(
		"OPENAI_API_KEY=sk-example\nPOSTGRES_URL=postgresql://example\n",
		encoding="utf-8",
	)
	monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
	monkeypatch.setenv("POSTGRES_URL", "postgresql://user:pass@localhost:5432/caris")

	assert not (env_test_dir / ".env").exists()

	_import_fresh_env_module()


def test_env_import_loads_dotenv_when_present(monkeypatch, env_test_dir) -> None:
	monkeypatch.chdir(env_test_dir)
	(env_test_dir / ".env.example").write_text("FROM_DOTENV=example\n", encoding="utf-8")
	(env_test_dir / ".env").write_text("FROM_DOTENV=loaded\n", encoding="utf-8")
	monkeypatch.delenv("FROM_DOTENV", raising=False)

	_import_fresh_env_module()

	assert os.environ["FROM_DOTENV"] == "loaded"


def test_env_import_requires_every_env_example_variable(monkeypatch, env_test_dir) -> None:
	monkeypatch.chdir(env_test_dir)
	(env_test_dir / ".env.example").write_text(
		"PRESENT_ENV=example\nMISSING_ENV=example\n",
		encoding="utf-8",
	)
	monkeypatch.setenv("PRESENT_ENV", "set")
	monkeypatch.delenv("MISSING_ENV", raising=False)

	with pytest.raises(RuntimeError, match="MISSING_ENV must be set"):
		_import_fresh_env_module()


def test_env_import_rejects_empty_env_example(monkeypatch, env_test_dir) -> None:
	monkeypatch.chdir(env_test_dir)
	(env_test_dir / ".env.example").write_text("", encoding="utf-8")

	with pytest.raises(RuntimeError, match=".env.example must define"):
		_import_fresh_env_module()
