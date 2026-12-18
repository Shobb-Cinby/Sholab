## Summary

Briefly describe what this PR changes and why.

## Related Issues

Closes #

## Verification Checklist

- [ ] `uv run --python 3.12 ruff check backend colab_templates packages/colab-studio-mcp scripts/`
- [ ] `uv run --python 3.12 mypy --strict backend/app packages/colab-studio-mcp/colab_studio_mcp scripts/`
- [ ] `PYTHONPATH=backend uv run --python 3.12 python scripts/check_api_contract.py`
- [ ] `uv run --python 3.12 python scripts/check_open_source_hygiene.py`
- [ ] `uv run --python 3.12 pytest -v --tb=short backend/tests/`
- [ ] `npm --prefix frontend run typecheck && npm --prefix frontend run build`
- [ ] Updated `README.md` / `README.zh-CN.md` (if user-facing behavior changed)
- [ ] Confirmed zero hardcoded domains, secrets, or CRLF line endings
