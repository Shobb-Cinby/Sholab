---
name: Bug Report
about: Report a reproducible bug in Colab Model Studio or colab-studio-mcp
title: "[Bug]: "
labels: ["bug"]
---

## Summary

A clear and concise description of what went wrong.

## Component

- [ ] Backend Control Plane (`backend/app`)
- [ ] Frontend Web UI (`frontend/`)
- [ ] Colab Workers / Templates (`colab_templates/`)
- [ ] Standalone MCP Server (`packages/colab-studio-mcp`)
- [ ] Deployment / Docs (`deploy/`, `examples/`)

## Steps to Reproduce

1. ...
2. ...
3. ...

## Expected Behavior

What you expected to happen.

## Actual Behavior & Logs

Paste sanitized error messages, HTTP status codes, or `pytest` output (**redact all tokens, cookies, and private URLs**).

```text
```

## Environment

- OS / Architecture: (e.g., Ubuntu 24.04 x86_64)
- Python version: (e.g., 3.12.x)
- Driver mode: (`mock` / `real`)
- Colab GPU tier (if applicable): (`T4` / `L4` / `A100` / `G4` / `H100`)
- MCP Client (if applicable): (e.g., Hermes Agent, Claude Desktop, Cherry Studio)
