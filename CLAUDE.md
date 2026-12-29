# Project rules

- Only work on public repositories owned by `Junaidjameel773`. Never touch private repositories.
- One issue per PR. The PR body must contain `Closes #N`.
- Tests and lint must pass before a PR is opened or merged:
  `uv run ruff check && uv run ruff format --check && uv run pytest`
- When a feature ships, update the Features and Usage tables in `README.md` in the same PR.
- No AI attribution in commits, PRs, issues, code or docs.
- Keep code simple. Prefer the standard library, and add a dependency only when it clearly pays off.
- No emojis in headings.
- Never commit `.env` or the `.claude/` folder.

## Testing and GPU work

- CI and all default tests run on CPU against the fake streaming server in `tests/conftest.py`.
- Issues labeled `gpu` need a real NVIDIA GPU. Size models for an RTX 3060 Ti (8 GB VRAM).
- Never invent benchmark numbers. Published results must come from a real run, with the
  hardware, server version, model and settings recorded next to them.
