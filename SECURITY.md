# Security Policy

## Security Architecture & Built-In Defenses

Colab Model Studio is designed to run on a private workstation or Linux VPS controlling remote Google Colab GPU runtimes. The following security boundaries are enforced in code and tested continuously:

| Boundary | Enforcement Mechanism |
| :--- | :--- |
| **Control Plane vs Inference Isolation** | `/api/admin/*` strictly requires an active session cookie (`cms_session`). Any `Authorization: Bearer sk-colab-*` key sent to `/api/admin/*` returns `403 Forbidden`. |
| **CSRF & CSWSH Protection** | Cookie-authenticated mutations enforce `SameSite=Lax` session cookies, `Sec-Fetch-Site: cross-site` rejection, and strict `Origin`/`Referer` allowlist verification (rejecting malformed `Referer` headers and `HTTPS` → `HTTP` scheme downgrades). WebSocket proxies (`/comfyui/{id}/*`) validate active sessions, non-disabled sub-accounts, and same-origin/scheme headers. |
| **Trusted Proxy & Rate-Limit Integrity** | Login brute-force rate limiting trusts `CF-Connecting-IP` only when `COLAB_STUDIO_TRUST_CLOUDFLARE_HEADERS=true` behind a local trusted proxy; by default (`false`), it extracts the rightmost non-loopback `X-Forwarded-For` hop so spoofed `CF-Connecting-IP` headers cannot bypass rate limits. |
| **Credential & Secret Storage** | Passwords use `scrypt`; API keys store only `SHA-256` hashes; `HF_TOKEN` / `CIVITAI_TOKEN` are encrypted at rest via `PBKDF2-HMAC-SHA256` + Encrypt-then-MAC (`backend/app/auth/secrets_vault.py`). |
| **Ephemeral Colab Secret Injection** | Runtime secrets are passed via a `0600` temp file (`--secrets-file`) that `bootstrap_gpu.py` restricts to `0600` and unlinks immediately upon loading — never via CLI arguments or logs. |
| **SSRF & DNS-Rebinding Prevention** | Multimodal `image_url` accepts only bounded inline `data:image/*;base64,...` (`http(s)://` and `file://` return `400 remote_url_forbidden`). Model weight downloads pin validated public IPs across every redirect hop (`_PinnedHTTPSConnection`). |
| **Two-Tier MCP Isolation** | `colab-studio-mcp --mode inference` uses only a scoped `sk-colab-*` key (12 tools). `--mode admin` (30 tools) is restricted to loopback (`127.0.0.1` / `localhost` / `::1`) by default and loads least-privilege `operator` credentials from a `0600` `--env-file`. |
| **Colab Watchdog Guardrails** | Both client-side (`colab_studio_mcp/guardrails.py`) and server-side (`backend/app/colab/watchdog_guard.py`) statically block `rclone`, user-space FUSE, external reverse tunnels (`cloudflared`/`ngrok`/`frpc`/`tailscale`/`ssh -R`), and miners before executing code on Colab. |

## Recommended Operator Practices

- Keep the control plane bound to `127.0.0.1:39180` behind TLS termination (Caddy, Nginx, or Cloudflare Tunnel) and set `COLAB_STUDIO_COOKIE_SECURE=true` in production.
- Keep `COLAB_STUDIO_TRUST_CLOUDFLARE_HEADERS=false` (the default) behind standard Nginx or Caddy reverse proxies; set `COLAB_STUDIO_TRUST_CLOUDFLARE_HEADERS=true` **only** when traffic exclusively enters via Cloudflare or Cloudflare Tunnel (`cloudflared`).
- Create a dedicated least-privilege `operator` sub-account (e.g. `studio_operator`, with only `fleet:read`, `fleet:launch`, `fleet:stop`, `playground:use`) for local AI agents using `colab-studio-mcp --mode admin`.
- Never expose `--mode admin` over untrusted networks, and never hand an `admin`/`operator` password to external public-facing agents — give external agents `--mode inference` with a scoped `sk-colab-*` key instead.
- Store admin/MCP `.env` files with `chmod 600` outside the repository.
- Run `uv run --python 3.12 python scripts/check_open_source_hygiene.py` before pushing commits to catch accidental secret leaks.

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, please report them privately using one of the following channels:
1. Open a private **GitHub Security Advisory** ("Report a vulnerability") at https://github.com/Shobb-Cinby/Sholab/security/advisories/new (or via the repository's **Security** tab).
2. Include a clear description of the vulnerability, affected version/component, reproduction steps or proof-of-concept, and any suggested mitigation.

We aim to acknowledge reports within **72 hours** and coordinate a fix and disclosure timeline with the reporter.
