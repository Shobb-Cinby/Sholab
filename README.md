<div align="center">

# Sholab

**Turn Google Colab GPUs and Google Drive into a self-hosted, 24/7 OpenAI-compatible AI Studio, ComfyUI/TTS creative hub, and MCP-orchestrated compute fleet.**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-2F80ED.svg)](LICENSE)
[![MCP Server](https://img.shields.io/badge/MCP-30%20Tools%20%2812%20Inf%20%2B%2018%20Admin%29-3157FF)](packages/colab-studio-mcp/README.md)
[![OpenAI API](https://img.shields.io/badge/OpenAI%20API-%2Fv1%2F*%20Compatible-10A37F)](#openai-compatible-api)
[![Watchdog Safe](https://img.shields.io/badge/Colab%20Watchdog-Zero%20rclone%20%2F%20FUSE-16A34A)](SECURITY.md)

**English** | [简体中文](README.zh-CN.md)

[Architecture](#architecture) · [Key Features](#key-features) · [Quick Start](#quick-start) · [MCP & AI Agents](#mcp--ai-agent-orchestration) · [OpenAI API](#openai-compatible-api) · [Deployment](#production-deployment) · [Project Structure](#project-structure) · [Security](#security--guardrails)

</div>

---

## Why Sholab?

Running open-weight LLMs, ComfyUI pipelines, or multilingual TTS on Google Colab usually suffers from ephemeral timeouts, wasted idle GPU/CPU capacity, fractured notebook tabs, and account-risking `rclone`/FUSE or third-party reverse tunnels.

**Sholab** (*Colab Model Studio*) solves this end-to-end with a lightweight control plane you host on your own Linux VPS or workstation:

- **Unified Control Plane & OpenAI Gateway**: Manage `T4`, `L4`, `A100`, `G4`, and `H100` Colab runtimes from one responsive Web UI or expose them cleanly via `/v1/chat/completions`, `/v1/images/*`, `/v1/audio/*`, and `/v1/workflows/*`.
- **Graceful GPU VRAM Hot-Swap**: Keep an instance warm while smoothly swapping idle VRAM between **LLM ↔ ComfyUI ↔ TTS** without tearing down the Colab VM, SSH loopback tunnels, or local NVMe SSD weights.
- **Auto-Snag & 7×24h Resilience**: Automatically retry scarce GPUs (`until_success` / `fixed_count`) and maintain unattended uptime with `auto_respawn`, rolling 24-hour circuit breakers, and minimum CU balance floor guards.
- **Pure-Python Google Drive Cold/Hot Warehouse**: Sync weights, outputs, Voice LoRAs, and atomic agent task checkpoints over official **Google Drive API v3** — **zero `rclone`, zero user-space FUSE, zero external reverse tunnels** (`ngrok`/`cloudflared`/`frpc` inside Colab).
- **Agent-Native MCP Server (`colab-studio-mcp`)**: Connect **Hermes Agent**, **Claude Desktop**, **Cherry Studio**, **Cursor**, or **Cline** to orchestrate GPUs, scavenge idle CPU/RAM safely, and persist multi-step progress across VM restarts.

---

## Architecture

```mermaid
flowchart TD
    subgraph Clients["Users, Clients & AI Agents"]
        WebUI["Web Studio Console (Desktop & Mobile)"]
        OpenAIClients["OpenAI SDK / Open WebUI / Cherry Studio"]
        AgentClients["Hermes Agent / Claude / Cursor via colab-studio-mcp"]
    end

    subgraph ControlPlane["Colab Model Studio Control Plane (Local / Linux VPS :39180)"]
        API["FastAPI Gateway (/v1/*, /api/admin/*, /comfyui/{id}/*)"]
        Auth["RBAC, Scoped API Keys, Secret Vault & Watchdog Guard"]
        DB["Persistent SQLite WAL Pool (1 Writer + 4 Read-Only)"]
        Orchestrator["Runtime Manager, Auto-Snag, 7x24 Respawn & DAG Workflows"]
    end

    subgraph Tunnel["Official Colab SSH Loopback Tunnels (127.0.0.1:39200-39249)"]
        SSH["Zero external tunnels inside Colab"]
    end

    subgraph ColabGPU["Google Colab GPU Runtime (T4 / L4 / A100 / G4 / H100)"]
        LLM["LLM / VLM Worker (:8191, /internal/unload)"]
        Comfy["ComfyUI Engine (:8188, /free)"]
        TTS["Multilingual TTS & Voice LoRA (:8190, /internal/unload)"]
        Custom["Watchdog-Guarded Python Scavenging (cell_custom)"]
        NVMe["Local NVMe SSD Cache (/content/models, /content/state)"]
    end

    subgraph GDrive["Google Drive API v3 Cold/Hot Warehouse"]
        DriveSync["Pure-Python cms_gdrive_sync.py (Zero rclone / FUSE)"]
        DriveData["Weights, Outputs, Voice LoRAs & agent_checkpoints"]
    end

    WebUI --> API
    OpenAIClients -->|"Bearer sk-colab-*"| API
    AgentClients -->|"MCP stdio (--mode inference | admin)"| API
    API --> Auth
    API --> DB
    API --> Orchestrator
    Orchestrator --> SSH
    SSH --> LLM
    SSH --> Comfy
    SSH --> TTS
    SSH --> Custom
    LLM --- NVMe
    Comfy --- NVMe
    TTS --- NVMe
    Custom --- NVMe
    NVMe <-->|"Drive API v3"| DriveSync
    DriveSync <--> DriveData
```

---

## Key Features

| Capability | Highlights |
| :--- | :--- |
| **OpenAI-Compatible LLM / VLM** | Resident LRU `llm_worker.py` (`llama-cpp` GGUF + `transformers`/VLM), SSE streaming, Tool/Function Calling, global `/v1/chat/completions` & pinned `/instances/{id}/v1/chat/completions`, strict inline-base64 Vision SSRF protection. |
| **ComfyUI & Multi-Model DAGs** | Reverse-proxied live ComfyUI canvas (`/comfyui/{id}/`), lazy-loaded `@xyflow/react` node editor, cross-instance chaining (`generate_text` → `generate_image` / `generate_video` / `generate_audio`), A/B wipe stage, async `/v1/workflows/{id}/run`. |
| **Multilingual Voice Studio** | Dedicated `/voices` workbench supporting **Qwen3-TTS**, **VoxCPM2**, **OmniVoice**, **Kokoro-82M**, **IndexTTS 2.5**, **Fun-CosyVoice3**, and **GPT-SoVITS V5**; persistent Voice Bank (`voc_*`), zero-shot cloning, VoiceDesign, movie/multi-speaker vocal extraction, and GPU PEFT LoRA fine-tuning. |
| **Graceful GPU VRAM Hot-Swap** | `POST /api/admin/runtimes/{id}/vram/unload`, `llm/warmup`, `PATCH models`, and one-call MCP `studio_switch_workload` smoothly swap `LLM ↔ ComfyUI ↔ TTS` while keeping local NVMe weights and SSH tunnels alive. |
| **Auto-Snag & 7×24h Keep-Alive** | `provision_retry_mode` (`until_success` / `fixed_count`) for scarce GPUs; three keep-alive tiers (`idle_reap`, `manual_sticky`, `auto_respawn`) with rolling 24h respawn budgets, consecutive-failure circuit breakers, and minimum CU floor protection. |
| **Google Drive Cold/Hot Warehouse** | Pure-Python Drive API v3 (`cms_gdrive_sync.py`) syncs outputs, models, workspace files, voice LoRAs, and atomic task checkpoints (`/content/state/agent_checkpoints/<task_id>.json`) — zero `rclone` or FUSE risk. |
| **Standalone Two-Tier MCP Server** | Zero-backend-dependency [`packages/colab-studio-mcp`](packages/colab-studio-mcp/README.md) (`httpx` only): `--mode inference` (12 scoped tools) for external agents, `--mode admin` (30 tools, loopback-only) for private fleet control & Watchdog-guarded Python scavenging. |
| **Hardened Control Plane & UI** | Persistent SQLite WAL pool (1 writer + 4 `query_only=ON` readers, `<0.5ms/op`), PBKDF2 secret vault, DNS-pinning SSRF guard, React 19 + Tailwind CSS v4 + `⌘K` Command Palette responsive across desktop & mobile. |

<details>
<summary><strong>Deep Dive: Voice Studio, Workflow Lifecycle & Persistent SQLite Pool</strong></summary>

- **Movie & Multi-Speaker Vocal Extraction (`/voices/extract`)**: Chains **BS-RoFormer / Demucs** vocal separation → **Faster-Whisper (Silero VAD)** multilingual transcription → **SpeechBrain ECAPA-TDNN** speaker clustering & anchor tracking (with instant zero-GPU re-filtering and VPS `ffmpeg` fallback) to build clean 6–15s Voice Bank references or cross-episode LoRA datasets.
- **Two-Tier Workflow Library & Workspace**: Clean separation between `WorkflowLibraryManager` (search, category filters, custom workflows, clone/export/publish/hide official templates) and `WorkflowWorkspace` (`@xyflow/react` canvas on desktop, card stream + bottom sheet on `<1024px` mobile, plus `prompt_transform` / `generate_text` nodes).
- **Persistent SQLite WAL Pool & Port Mutex Triggers**: Instance-scoped async pool (`WAL` + `synchronous=NORMAL` + `256MB mmap`) with database-level triggers (`trg_runtimes_port_excl_ins` / `upd`) and partial unique indexes physically preventing `comfy_local_port` / `tts_local_port` / `llm_local_port` collisions across active runtimes.
- **Runtime Secret Vault (`HF_TOKEN` / `CIVITAI_TOKEN`)**: Encrypted at rest via pure-stdlib `PBKDF2-HMAC-SHA256` + Encrypt-then-MAC (`backend/app/auth/secrets_vault.py`) and injected into Colab via a `0600` temp `--secrets-file` immediately unlinked at bootstrap.

</details>

---

## Quick Start

### Prerequisites

- **Python 3.12+** (pinned in `.python-version`) and [`uv`](https://docs.astral.sh/uv/)
- **Node.js 22+** and `npm` (for building the Web Studio frontend)

### 1. Clone & Configure (Local Mock Mode)

```bash
git clone https://github.com/Shobb-Cinby/Sholab.git
cd Sholab

# Sync Python 3.12 virtualenv and all extras
uv sync --python 3.12 --all-extras

# Copy environment template (defaults to COLAB_STUDIO_DRIVER_MODE=mock)
cp .env.example .env
```

Generate a local admin password hash (`scrypt`) and session secret (add both to `.env`):

```bash
uv run --python 3.12 python -c "import sys; sys.path.insert(0, 'backend'); from app.auth.crypto import hash_password; print(hash_password('change-me'))"
python3 -c "import secrets; print(secrets.token_urlsafe(32))"
```

### 2. Build Frontend & Launch Backend

```bash
# Build production frontend assets into backend/static/
npm --prefix frontend install
npm --prefix frontend run build

# Start control plane on 127.0.0.1:39180 (tunnel pool 39200-39249)
uv run --python 3.12 uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 39180
```

Open **`http://127.0.0.1:39180`** in your browser or check `GET http://127.0.0.1:39180/healthz`.

> For hot-reload frontend development, run `npm --prefix frontend run dev` alongside the backend.

---

## MCP & AI Agent Orchestration

[`packages/colab-studio-mcp`](packages/colab-studio-mcp/README.md) is a standalone **JSON-RPC 2.0 MCP stdio server** with zero Studio backend imports (stdlib + `httpx` only). It enforces strict two-tier privilege separation:

| Mode | Auth & Network | Tools | Intended Use |
| :--- | :--- | :---: | :--- |
| **`--mode inference`** | Scoped `Bearer sk-colab-*` key (blocked from `/api/admin/*` with `403`); any HTTPS URL | **12** | Public-facing bots, shared clients, isolated A2A sub-agents (`studio_chat` with `tools`/`tool_choice`/`top_p`/`stop` & inline vision, image/video/TTS, DAG workflows) |
| **`--mode admin`** | Least-privilege `operator` sub-account (e.g. `studio_operator`, `--env-file` `0600`); **loopback-only** by default | **30** | Private local/VPS operator agent (fleet control, VRAM hot-swap, auto-snag, GDrive checkpoints, safe Python scavenging) |

### Run Standalone MCP Server

```bash
# Install standalone package
pip install ./packages/colab-studio-mcp

# 1) External / Inference-only agent (12 tools)
COLAB_STUDIO_URL=https://studio.example.com \
COLAB_STUDIO_API_KEY=sk-colab-your-scoped-key \
  colab-studio-mcp --mode inference

# 2) Private local operator agent (30 tools; ~/.config/colab-studio-mcp.env 0600 with COLAB_STUDIO_ADMIN_USERNAME=studio_operator)
colab-studio-mcp \
  --mode admin \
  --base-url http://127.0.0.1:39180 \
  --env-file ~/.config/colab-studio-mcp.env
```

### Example End-to-End Agent Workflow (4-Hop Loop)

1. **Inspect & Scavenge**: Agent calls `studio_list_runtimes` to find an idle `L4` with `inflight_requests == 0` and spare CPU/RAM.
2. **Checkpoint Progress**: Agent calls `studio_save_checkpoint` to atomically save task state to `/content/state/agent_checkpoints/<task_id>.json` and flush it to Google Drive API v3.
3. **Graceful VRAM Hot-Swap**: Agent calls `studio_switch_workload(runtime_id, target="comfyui", models=[...])` — Studio flushes Drive, unloads LLM VRAM via `/internal/unload` (preserving NVMe SSD weights), starts ComfyUI once on the same tunnel, and runs generation.
4. **Restore & Resume**: After switching back or after an `auto_respawn`, the agent calls `studio_load_checkpoint` (auto-pulling from Google Drive cold storage) and `studio_warmup_llm` to resume seamlessly.

### Ready-to-Use Client & A2A Templates

See [`examples/`](examples/) for copy-pasteable configs:

- **Hermes Agent** (Admin MCP + isolated `colab-hub` A2A v1.0 profile + DevOps skill): [`examples/hermes/`](examples/hermes/)
- **Claude Desktop**: [`examples/claude-desktop/claude_desktop_config.example.json`](examples/claude-desktop/claude_desktop_config.example.json)
- **Cherry Studio**: [`examples/cherry-studio/README.md`](examples/cherry-studio/README.md)
- **Open WebUI**: [`examples/open-webui/docker-compose.example.yml`](examples/open-webui/docker-compose.example.yml)

---

## OpenAI-Compatible API

Colab Model Studio exposes standard OpenAI routes (`/v1/models`, `/v1/chat/completions`, `/v1/images/generations`, `/v1/images/edits`, `/v1/audio/speech`, `/v1/audio/voices`, `/v1/audio/clone`, `/v1/audio/design`, `/v1/workflows/{id}/run`) as well as pinned-instance endpoints (`/instances/{runtime_id}/v1/*`).

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:39180/v1",
    api_key="sk-colab-your-api-key",
)

# 1) Streaming Chat (SSE)
stream = client.chat.completions.create(
    model="qwen3-8b-instruct",
    messages=[
        {"role": "system", "content": "You are a concise infrastructure engineer."},
        {"role": "user", "content": "Summarize SQLite WAL read/write isolation in 3 bullet points."},
    ],
    temperature=0.7,
    max_tokens=512,
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
print()

# 2) Function / Tool Calling
tool_resp = client.chat.completions.create(
    model="qwen3-8b-instruct",
    messages=[{"role": "user", "content": "Check today's weather in Tokyo."}],
    tools=[
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get live weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ],
    tool_choice="auto",
)
print(tool_resp.choices[0].message.tool_calls)

# 3) Multimodal Vision (Inline Base64 Only — external URLs are blocked for SSRF safety)
TINY_PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
vision_resp = client.chat.completions.create(
    model="qwen2.5-vl-7b-instruct",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe the composition and colors of this image."},
                {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URL}},
            ],
        }
    ],
    max_tokens=256,
)
print(vision_resp.choices[0].message.content)
```

---

## Production Deployment

The control plane binds only to `127.0.0.1:39180` (with SSH loopback tunnels on `39200-39249`). Expose it behind your own domain using TLS termination:

1. **Configure `/etc/colab-model-studio/env`** (based on [`.env.example`](.env.example)):
   - Set `COLAB_STUDIO_DRIVER_MODE=real`, `COLAB_STUDIO_COOKIE_SECURE=true`, and `COLAB_STUDIO_PUBLIC_BASE_URL=https://studio.example.com` (automatically added to the CORS/CSRF allowlist). Keep `COLAB_STUDIO_TRUST_CLOUDFLARE_HEADERS=false` behind standard Nginx/Caddy proxies; set `true` only when traffic enters exclusively via Cloudflare / Cloudflare Tunnel.
2. **Deploy via systemd**:
   - Release & rollback scripts: [`deploy/deploy.sh`](deploy/deploy.sh) and [`deploy/rollback.sh`](deploy/rollback.sh)
   - Service unit: [`deploy/colab-model-studio.service`](deploy/colab-model-studio.service)
3. **Reverse Proxy**:
   - **Caddy**: [`deploy/Caddyfile.example`](deploy/Caddyfile.example)
   - **Cloudflare Tunnel**: [`deploy/cloudflared-colab-studio.yml.example`](deploy/cloudflared-colab-studio.yml.example) + [`deploy/cloudflared-colab-studio.service`](deploy/cloudflared-colab-studio.service)
4. **One-Time Google Colab ADC Auth** (as the service user):

```bash
su - colabstudio -c "gcloud auth application-default login --no-launch-browser \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory"

su - colabstudio -c "/opt/colab-model-studio/current/.venv/bin/colab --auth adc \
  --config /var/lib/colab-model-studio/colab-cfg/colab.json usage"
```

---

## Project Structure

```text
Sholab/
├── backend/
│   ├── app/                  # FastAPI control plane, SQLite WAL pool, auth/vault, Colab manager,
│   │                         # Watchdog guard, workflow DAG engine, voice extraction & routers
│   ├── static/               # Vite production frontend output (ignored except .gitkeep)
│   └── tests/                # Unit, integration, invariant & shrinking property-based tests
├── frontend/                 # React 19 + TypeScript 5.8 + Tailwind CSS v4 + Vite 6 Web Studio
├── packages/
│   └── colab-studio-mcp/     # Standalone zero-backend-dependency MCP stdio server package
├── colab_templates/          # Colab GPU workers (llm_worker, tts_worker, tts_finetune, tts_extract,
│                             # bootstrap_gpu, cms_gdrive_sync, cms_studio_bridge) & ComfyUI JSONs
├── examples/                 # Sanitized Hermes (MCP + A2A), Claude Desktop, Cherry Studio & Open WebUI configs
├── deploy/                   # Linux VPS deploy/rollback scripts, systemd units, Caddy & Cloudflared templates
├── scripts/                  # Contract check, open-source hygiene gate & MCP CLI launcher
├── docs/                     # Architecture invariants & milestone ledger (TASK_BOARD.md)
├── .github/                  # GitHub Actions CI workflow, Issue & PR templates
├── DESIGN.md / PRODUCT.md    # UI design system (Concentric Warm-Gray & Cobalt Precision v2.0) & product spec
├── CONTRIBUTING.md           # Developer setup, quality gates & PR guidelines
├── SECURITY.md               # Security architecture & vulnerability disclosure policy
└── LICENSE                   # Apache License 2.0
```

---

## Quality Gates & Testing

Run the full verification suite locally (matches [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

```bash
# 1. Lint & strict static typing
uv run --python 3.12 ruff check backend colab_templates packages/colab-studio-mcp scripts/
uv run --python 3.12 mypy --strict backend/app packages/colab-studio-mcp/colab_studio_mcp scripts/

# 2. Backend <-> Frontend DTO contract & open-source hygiene (secrets + LF endings)
PYTHONPATH=backend uv run --python 3.12 python scripts/check_api_contract.py
uv run --python 3.12 python scripts/check_open_source_hygiene.py

# 3. Full test suite (unit + integration + property-based & invariant suite)
uv run --python 3.12 pytest -v --tb=short backend/tests/

# 4. Frontend typecheck & production build
npm --prefix frontend run typecheck && npm --prefix frontend run build
```

Deterministic reproduction of shrinking property-based tests (`backend/tests/prop_engine.py`):

```bash
CMS_PROP_SEED=20261130 uv run --python 3.12 pytest -v backend/tests/test_properties_and_invariants.py
```

---

## Security & Guardrails

1. **Strict Control/Inference Isolation (`INV|AUTH`)**: `/api/admin/*` requires an active session cookie (`SameSite=Lax`); sending `Bearer sk-colab-*` to any admin route always returns `403 Forbidden`. Cookie mutations reject `Sec-Fetch-Site: cross-site`, enforce strict `Origin`/`Referer` allowlist matching, and block `HTTPS` → `HTTP` scheme downgrades; safe methods (`GET`/`HEAD`/`OPTIONS`) run on read-only SQLite connections with zero RPM deduction.
2. **At-Rest Encryption & Ephemeral Secret Injection**: Passwords use `scrypt`, API keys store `SHA-256` hashes only, and `HF_TOKEN` / `CIVITAI_TOKEN` use `PBKDF2-HMAC-SHA256` Encrypt-then-MAC and are injected via an immediately unlinked `0600` temp file.
3. **SSRF & DNS-Rebinding Defense**: Multimodal vision rejects all external `http(s)://`/`file://` URLs; model downloads pin validated public IPs across redirects (`_PinnedHTTPSConnection`).
4. **Colab Watchdog Static Guardrails**: Double-enforced (MCP client + backend API) static analysis blocks `rclone`, user-space FUSE, third-party reverse tunnels (`cloudflared`/`ngrok`/`frpc`/`tailscale`), and miners before execution on Colab.

See [SECURITY.md](SECURITY.md) for full details and vulnerability reporting.

---

## Contributing & License

- Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) and review active architecture invariants in [docs/TASK_BOARD.md](docs/TASK_BOARD.md).
- Licensed under the **[Apache License 2.0](LICENSE)**.
