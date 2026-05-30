from pathlib import Path
import tomllib

from version import CARIS_VERSION


def test_package_version_matches_runtime_caris_version() -> None:
	pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

	assert pyproject["project"]["version"] == CARIS_VERSION
