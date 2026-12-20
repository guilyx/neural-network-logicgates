# Contributing

Small study project, light process.

## Setup

- Python: [uv](https://docs.astral.sh/uv/) and Python 3.12+.
- Web playground: Node 22 (`.nvmrc`).

```bash
uv sync                      # creates .venv with the dev tools
uv run pytest
cd web && npm ci && npm run dev
```

## Making a change

1. Open an issue first for anything bigger than a small fix.
2. Branch from `master`: `fix/…`, `feat/…` or `docs/…`.
3. `src/logicgates/network.py` is the reference implementation and `web/src/network.ts` is its port.
   If you change the maths, change both, then regenerate the reference runs the web tests compare against:

   ```bash
   uv run logicgates fixtures
   ```

4. Run the checks:

   ```bash
   uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
   cd web && npm run check && npm run build
   ```

5. If a change makes `docs/LEARNING.md` wrong (a line link, a flashcard answer), fix it in the same PR.

## Commit messages

[Conventional Commits](https://www.conventionalcommits.org/): `feat: add ReLU`, `fix: …`, `docs: …`.

Security issues go through [SECURITY.md](SECURITY.md), not public issues.
