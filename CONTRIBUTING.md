# Contributing to Colab Model Studio

Thank you for your interest in contributing to **Colab Model Studio**!

## Development Setup

### Prerequisites
- **Python 3.12+** (locked via `.python-version`) and [`uv`](https://docs.astral.sh/uv/)
- **Node.js 22+** and `npm` (for `frontend/`)

### Bootstrap Locally

```bash
# 1. Install Python dependencies (including dev tools)
uv sync --python 3.12 --all-extras

# 2. Copy local environment template (defaults to mock Colab driver)
cp .env.example .env

# 3. Install frontend dependencies
npm --prefix frontend install
```

Start the backend control plane in mock mode (`http://127.0.0.1:39180`):

```bash
uv run --python 3.12 uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 39180
```

Start the Vite dev server (proxies API requests to `127.0.0.1:39180`):

```bash
npm --prefix frontend run dev
```

## Required Quality Gates

Before opening a pull request, run every verification check locally and ensure all checks pass:

```bash
# 1. Lint (Python: backend, Colab templates, standalone MCP package, scripts)
uv run --python 3.12 ruff check backend colab_templates packages/colab-studio-mcp scripts/

# 2. Strict static type checking
uv run --python 3.12 mypy --strict backend/app packages/colab-studio-mcp/colab_studio_mcp scripts/

# 3. Backend <-> Frontend API DTO contract parity
PYTHONPATH=backend uv run --python 3.12 python scripts/check_api_contract.py

# 4. Open-source hygiene (anti-secret-leak, anti-personal-string, strict LF line endings)
uv run --python 3.12 python scripts/check_open_source_hygiene.py

# 5. Full test suite (unit, integration, property-based & invariant tests)
uv run --python 3.12 pytest -v --tb=short backend/tests/

# 6. Frontend typecheck & production bundle
npm --prefix frontend run typecheck && npm --prefix frontend run build

# 7. Standalone MCP package zero-backend-import check
PYTHONPATH=packages/colab-studio-mcp uv run --python 3.12 python -c "import colab_studio_mcp"
```

### Reproducing Property-Based Test Failures

`backend/tests/test_properties_and_invariants.py` uses a zero-dependency shrinking engine (`backend/tests/prop_engine.py`). If a random seed uncovers a counterexample, reproduce it deterministically with:

```bash
CMS_PROP_SEED=<printed-seed> uv run --python 3.12 pytest -v backend/tests/test_properties_and_invariants.py
```

## Architecture & Coding Invariants

Please preserve these core invariants when modifying the codebase:

1. **Auth & RBAC Isolation (`INV|AUTH`)**:
   - `/api/admin/*` MUST only accept active admin/operator session cookies and reject `Authorization: Bearer sk-colab-*` with `403 Forbidden`.
   - Safe methods (`GET`, `HEAD`, `OPTIONS`) MUST remain read-only (`PRAGMA query_only=ON` read pool) and MUST NOT consume API key RPM quota.
2. **Standalone MCP Decoupling**:
   - `packages/colab-studio-mcp/` MUST remain zero-dependency beyond Python stdlib + `httpx`, with zero imports from `backend/app`.
3. **Colab Watchdog Safety**:
   - Never introduce `rclone`, user-space FUSE mounts (`fusermount`/`fuse3`/`sshfs`), or external reverse tunnels (`cloudflared`/`ngrok`/`frpc`/`tailscale`) inside `colab_templates/` or Colab execution helpers. Use pure-Python Google Drive API v3 (`cms_gdrive_sync.py`) and official Colab SSH tunnels only.
4. **Strict LF Line Endings**:
   - `.sh`, `.service`, `.yml`, `.yaml`, `colab_templates/*.py`, `deploy/*`, `scripts/*.py`, and `packages/**/*.py` MUST use LF (`\n`) line endings (enforced by `.gitattributes` and `scripts/check_open_source_hygiene.py`).
5. **Minimal Dependency Footprint**:
   - Do not add heavy third-party packages to root `pyproject.toml` without discussing the tradeoff in an issue first.

## Pull Request Process

1. Keep PRs focused on a single feature, bugfix, or documentation improvement.
2. Add or update unit/integration tests in `backend/tests/` for any behavioral change.
3. Update `README.md` and `README.zh-CN.md` (and `docs/TASK_BOARD.md` for architecture milestones) when changing user-facing workflows, APIs, or CLI flags.
4. Fill out the PR template checklist and confirm all CI checks are green.

## License

By contributing to Colab Model Studio, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
