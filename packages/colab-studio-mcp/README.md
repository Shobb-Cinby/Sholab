# `colab-studio-mcp`

> **Docs**: [Main README (English)](../../README.md) · [主文档（简体中文）](../../README.zh-CN.md) · [Hermes / Claude / Cherry Examples](../../examples/)

A standalone, zero-backend-dependency (**Python stdlib + `httpx`**) **Model Context Protocol (MCP)** JSON-RPC 2.0 `stdio` server for **[Colab Model Studio](../../README.md)**.

Connect **Hermes Agent**, **Claude Desktop**, **Claude Code**, **Cherry Studio**, **Cursor**, or **Cline** directly to your Google Colab GPU fleet and Google Drive cold/hot warehouse.

---

## Two-Tier Security Model

| Mode | CLI Flag | Auth | Network Default | Tools | Target Audience |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Inference** | `--mode inference` | Scoped `Bearer sk-colab-*` key (physically blocked from `/api/admin/*` with `403`) | Any HTTPS URL | **12** | External agents, shared bots, A2A sub-agents |
| **Admin** | `--mode admin` | Dedicated Studio `operator` sub-account (`--env-file` `0600`) | **Loopback only** (`127.0.0.1` / `localhost` / `::1`) | **30** | Private local/VPS operator agent (fleet control, VRAM hot-swap, GDrive checkpoints) |

---

## Installation

```bash
# Install standalone package (no Studio backend dependency)
pip install ./packages/colab-studio-mcp

# Or run directly from a monorepo checkout
uv run --python 3.12 python scripts/colab_studio_mcp.py --mode inference
```

---

## Quick Start

### 1. External / Inference-Only Mode (12 Tools)

```bash
COLAB_STUDIO_URL=https://studio.example.com \
COLAB_STUDIO_API_KEY=sk-colab-your-scoped-key \
  colab-studio-mcp --mode inference
```

### 2. Local Operator / Admin Mode (30 Tools)

Create a `0600` credentials file (`~/.config/colab-studio-mcp.env`):

```ini
COLAB_STUDIO_ADMIN_USERNAME=studio_operator
COLAB_STUDIO_ADMIN_PASSWORD=replace-with-strong-operator-password
```

Launch in admin mode:

```bash
chmod 600 ~/.config/colab-studio-mcp.env
colab-studio-mcp \
  --mode admin \
  --base-url http://127.0.0.1:39180 \
  --env-file ~/.config/colab-studio-mcp.env
```

> **Note**: `--mode admin` refuses non-loopback URLs unless `COLAB_STUDIO_ALLOW_REMOTE_ADMIN=1` is explicitly set (for private VPN/Tailscale setups only). Over loopback `http://127.0.0.1`, it automatically handles Studio instances configured with `COLAB_STUDIO_COOKIE_SECURE=true`.

---

## Environment Variables

| Variable | Description | Default |
| :--- | :--- | :--- |
| `COLAB_STUDIO_URL` | Base URL of Colab Model Studio | `http://127.0.0.1:39180` |
| `COLAB_STUDIO_MCP_MODE` | `inference` or `admin` | `inference` |
| `COLAB_STUDIO_API_KEY` | Scoped API key (`sk-colab-...`) for `inference` mode | *(unset)* |
| `COLAB_STUDIO_ADMIN_USERNAME` | Dedicated `operator` username for `admin` mode | *(unset)* |
| `COLAB_STUDIO_ADMIN_PASSWORD` | Operator password for `admin` mode (prefer `--env-file`) | *(unset)* |
| `COLAB_STUDIO_MCP_OUTPUT_DIR` | Local directory for downloaded audio/image/video artifacts | `<tmp>/colab-studio-mcp-outputs` |
| `COLAB_STUDIO_MIN_DISK_FREE_GB` | Minimum Colab NVMe free disk headroom before GPU hot-swap | `6.0` |
| `COLAB_STUDIO_ALLOW_REMOTE_ADMIN` | Set `1` to permit non-loopback URL in `admin` mode | `0` |

---

## Complete Tool Reference

### Inference Tools (12 — available in both `inference` & `admin` modes)

| Tool | Access | Purpose |
| :--- | :---: | :--- |
| `studio_list_models` | Read-only | List online/ready models exposed by Studio |
| `studio_chat` | Write | Chat, tool/function-calling (`tools`/`tool_choice`), or multimodal VLM completion (auto-encodes local `image_path` as inline base64) |
| `studio_generate_image` | Write | Generate images via online ComfyUI model (optional pinned runtime) |
| `studio_edit_image` | Write | Edit a local image via online image-editing model |
| `studio_generate_video` | Write | Submit async video generation task on a Colab video model |
| `studio_list_voices` | Read-only | List native TTS voices and saved Voice Bank (`voc_*`) profiles |
| `studio_synthesize_speech` | Write | Synthesize speech via online TTS model and save locally |
| `studio_clone_voice` | Write | Zero-shot voice cloning from a local reference audio clip |
| `studio_list_workflows` | Read-only | List published cross-instance multi-model DAG workflows |
| `studio_upload_workflow_asset` | Write | Upload local image/audio/video asset for workflow execution |
| `studio_run_workflow` | Write | Execute a multi-model DAG workflow (optional wait for completion) |
| `studio_get_run_or_job` | Read-only | Poll workflow runs, video tasks, jobs, or download outputs |

### Admin / Orchestration Tools (+18 — `admin` mode only, 30 total)

| Category | Tools | Capabilities |
| :--- | :--- | :--- |
| **Fleet & Auto-Snag / 7×24h** | `studio_list_runtimes`, `studio_get_quota`, `studio_launch_runtime`, `studio_stop_runtime` | Live VRAM/CPU/RAM/disk/CU telemetry; auto-snag retries (`until_success` / `fixed_count`); 7×24h `auto_respawn` with CU floor protection |
| **Graceful VRAM Hot-Swap** | `studio_unload_vram`, `studio_warmup_llm`, `studio_update_runtime_models`, `studio_switch_workload` | Safely hot-swap an idle Colab GPU between `llm`, `comfyui`, and `tts` while preserving NVMe weights and SSH tunnels |
| **ComfyUI Weights & Notebook** | `studio_list_comfy_models`, `studio_analyze_and_stage_comfy_models`, `studio_get_runtime_notebook` | Inspect installed/GDrive-cached weights, stage missing ComfyUI weights from Drive API v3, inspect notebook cells |
| **Safe Compute Scavenging** | `studio_run_safe_python` | Run Python on idle Colab CPU/RAM/GPU via `cell_custom` under double Watchdog guardrails (blocks `rclone`, FUSE, external tunnels, miners) |
| **GDrive Cold/Hot & Checkpoints** | `studio_mount_drive`, `studio_sync_drive_now`, `studio_save_checkpoint`, `studio_load_checkpoint` | Pure-Python Google Drive API v3 warehouse sync and atomic JSON progress checkpoints surviving VM restarts/respawns |
| **VPS Asset Library** | `studio_list_assets`, `studio_sync_runtime_outputs` | Browse VPS Studio assets and pull `/content/outputs` immediately from Colab |

---

## Client Configuration Examples

Ready-to-use templates live in [`examples/`](../../examples/):
- **Hermes Agent** (Admin MCP + isolated A2A `colab-hub` + Ops skill): [`examples/hermes/`](../../examples/hermes/)
- **Claude Desktop**: [`examples/claude-desktop/claude_desktop_config.example.json`](../../examples/claude-desktop/claude_desktop_config.example.json)
- **Cherry Studio**: [`examples/cherry-studio/README.md`](../../examples/cherry-studio/README.md)
- **Open WebUI**: [`examples/open-webui/docker-compose.example.yml`](../../examples/open-webui/docker-compose.example.yml)

## License

[Apache License 2.0](../../LICENSE)
