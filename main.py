"""Project entrypoint shim for `uv run python main.py`."""

from backend.entrypoint import main


if __name__ == "__main__":
	main()
