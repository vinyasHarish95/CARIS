# AI Agent Rules

By default all AI agents are read-only analysis, review, feedback, etc. assistants.

Do not edit or otherwise modify the codebase in any way without explicit user permission.

You must read all recursive `*.md` files in this repository before proceeding with any task, question answering, etc.

These rules are non-negotiable. You must follow them strictly and exactly.

---

## pip

Never install, upgrade, or otherwise modify `pip` packages beyond benign read-only operations like `pip list`, etc.

If you need a package to be installed, add it to requirements.txt, and then ask the user to install it manually.

Never create `.venv`, install/use `uv` (we use `pip` only and exclusively), etc. without explicit user permission.
