<div align="center">

# Sholab

**将 Google Colab GPU 与 Google Drive 打造为自托管、7×24 小时可自愈的 OpenAI 兼容多模态推理工坊、ComfyUI/语音创作台与 MCP 智能体算力集群。**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-2F80ED.svg)](LICENSE)
[![MCP Server](https://img.shields.io/badge/MCP-30%20工具%20%2812%20推理%20%2B%2018%20调度%29-3157FF)](packages/colab-studio-mcp/README.md)
[![OpenAI API](https://img.shields.io/badge/OpenAI%20API-%2Fv1%2F*%20兼容-10A37F)](#openai-兼容-api-调用)
[![Watchdog Safe](https://img.shields.io/badge/Colab%20防风控-零%20rclone%20%2F%20FUSE-16A34A)](SECURITY.md)

[English](README.md) | **简体中文**

[系统架构](#系统架构) · [核心特性](#核心特性) · [快速开始](#快速开始) · [MCP 与智能体联动](#mcp-与智能体联动) · [OpenAI API](#openai-兼容-api-调用) · [生产部署](#生产部署) · [项目结构](#项目结构) · [安全与防风控](#安全规范与防风控护栏)

</div>

---

## 为什么选择 Sholab？

在 Google Colab 上运行开源大模型、ComfyUI 生图/视频工作流或高保真多语种 TTS，常常面临会话断连、闲置算力浪费、Notebook 分散难管理，以及使用 `rclone`/FUSE 或第三方公网隧道触发风控封号等痛点。

**Sholab**（*Colab Model Studio*）通过部署在你自己的 Linux VPS 或本地工作站上的轻量级控制面，一站式打通完整算力链路：

- **统一控制面与 OpenAI 网关**：在一个桌面/移动端双端适配的 Web 控制台内管理 `T4`、`L4`、`A100`、`G4`、`H100` 等 Colab 实例，并对外暴露标准 `/v1/chat/completions`、`/v1/images/*`、`/v1/audio/*` 与 `/v1/workflows/*` 接口。
- **优雅显存热换载（VRAM Hot-Swap）**：在不销毁 Colab VM、不断开 SSH 隧道、不丢失本地 NVMe SSD 权重的前提下，将闲置 GPU 显存平滑切换于 **LLM ↔ ComfyUI ↔ TTS** 之间，榨干每一分算力。
- **自动抢卡与 7×24 小时保活自愈**：针对稀缺 GPU 支持 `until_success` / `fixed_count` 自动重试抢占，并内置 `auto_respawn` 无人值守自愈、滚动 24 小时重拉熔断与最低 CU 余额底线保护。
- **纯 Python Google Drive 冷热仓库**：基于官方 **Google Drive API v3** 同步权重、成品、Voice LoRA 与原子任务进度断点 — **零 `rclone`、零用户态 FUSE、零 Colab 内部第三方穿透隧道**（禁用 `ngrok`/`cloudflared`/`frpc`）。
- **原生 MCP 智能体生态（`colab-studio-mcp`）**：一键接入 **Hermes Agent**、**Claude Desktop**、**Cherry Studio**、**Cursor**、**Cline** 等智能体客户端，实现“用户 ↔ Agent/VPS ↔ Colab 集群 ↔ Google Drive”四跳闭环协同。

---

## 系统架构

```mermaid
flowchart TD
    subgraph Clients["用户、客户端与 AI 智能体"]
        WebUI["Web 控制台 (桌面端 & 移动端自适应)"]
        OpenAIClients["OpenAI SDK / Open WebUI / Cherry Studio"]
        AgentClients["Hermes Agent / Claude / Cursor via colab-studio-mcp"]
    end

    subgraph ControlPlane["Colab Model Studio 控制面 (本机 / Linux VPS :39180)"]
        API["FastAPI 网关 (/v1/*, /api/admin/*, /comfyui/{id}/*)"]
        Auth["RBAC 鉴权、作用域 API Key、密钥保险箱与 Watchdog 护栏"]
        DB["持久化 SQLite WAL 连接池 (1 写 + 4 只读)"]
        Orchestrator["集群调度、自动抢卡、7x24 自愈与工作流 DAG 引擎"]
    end

    subgraph Tunnel["官方 Colab SSH 回环隧道 (127.0.0.1:39200-39249)"]
        SSH["Colab 内部零第三方穿透隧道"]
    end

    subgraph ColabGPU["Google Colab GPU 运行时 (T4 / L4 / A100 / G4 / H100)"]
        LLM["LLM / VLM 常驻服务 (:8191, /internal/unload)"]
        Comfy["ComfyUI 引擎 (:8188, /free)"]
        TTS["多语种语音与 LoRA 微调 (:8190, /internal/unload)"]
        Custom["防风控 Python 闲置算力脚本 (cell_custom)"]
        NVMe["本地 NVMe SSD 缓存 (/content/models, /content/state)"]
    end

    subgraph GDrive["Google Drive API v3 冷热存储仓库"]
        DriveSync["纯 Python cms_gdrive_sync.py (零 rclone / FUSE)"]
        DriveData["模型权重、成品输出、音色 LoRA 与 agent_checkpoints"]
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

## 核心特性

| 核心能力 | 亮点说明 |
| :--- | :--- |
| **OpenAI 兼容对话 / 多模态** | 常驻 LRU `llm_worker.py`（兼容 `llama-cpp` GGUF 与 `transformers`/VLM），支持 SSE 流式输出、Tool/Function Calling、全局 `/v1/chat/completions` 与实例直连 `/instances/{id}/v1/chat/completions`，严格内联 Base64 视觉防 SSRF。 |
| **ComfyUI 与跨实例工作流** | 反向代理实时 ComfyUI 节点画布（`/comfyui/{id}/`），内置懒加载 `@xyflow/react` 编排画布，支持跨实例串联（`generate_text` → `generate_image` / `generate_video` / `generate_audio`）、同屏 A/B 擦除对比与 `/v1/workflows/{id}/run` 生产异步 API。 |
| **多语种语音与音色工坊** | 独立 `/voices` 语音工坊，集成 **Qwen3-TTS**、**VoxCPM2**、**OmniVoice**、**Kokoro-82M**、**IndexTTS 2.5**、**Fun-CosyVoice3** 与 **GPT-SoVITS V5**；提供持久音色库（`voc_*`）、零样本克隆、自然语言文生音色、影视多人人声定向采集与 GPU PEFT LoRA 微调。 |
| **优雅显存热换载** | 通过 `POST /api/admin/runtimes/{id}/vram/unload`、`llm/warmup`、`PATCH models` 及 MCP 一键编排工具 `studio_switch_workload`，在保留本地 NVMe 权重与 SSH 隧道的情况下平滑切换 `LLM ↔ ComfyUI ↔ TTS`。 |
| **自动抢卡与 7×24h 保活** | 支持稀缺 GPU 的 `until_success` / `fixed_count` 自动重试抢占；提供 `idle_reap`、`manual_sticky`、`auto_respawn` 三级保活策略，配套滚动 24 小时重拉配额、连续失败熔断与最低 CU 余额底线保护。 |
| **Google Drive 冷热与断点** | 纯 Python Drive API v3（`cms_gdrive_sync.py`）双向同步成品、权重、工作区、Voice LoRA 与原子任务进度断点（`/content/state/agent_checkpoints/<task_id>.json`），彻底告别 `rclone`/FUSE 风控隐患。 |
| **独立双层 MCP 服务包** | 零后端依赖的 [`packages/colab-studio-mcp`](packages/colab-studio-mcp/README.md)（仅依赖 `httpx`）：`--mode inference`（12 个作用域推理工具）供外放智能体使用，`--mode admin`（30 个全栈编排工具，默认仅限回环）供私人主控智能体使用。 |
| **高性能控制面与现代 UI** | 持久化 SQLite WAL 读写分离连接池（1 写 + 4 `query_only=ON` 只读，`<0.5ms/op`）、PBKDF2 密钥保险箱、DNS-Pinning 防 SSRF、React 19 + Tailwind CSS v4 + `⌘K` 全局命令面板，桌面端与手机端双端自适应。 |

<details>
<summary><strong>深入了解更多架构细节（人声采集、两层工作流与 SQLite 引擎）</strong></summary>

- **影视/多人角色人声定向采集（`/voices/extract`）**：免 HF Token 串联 **BS-RoFormer / Demucs** 人声剥离 → **Faster-Whisper（Silero VAD）** 多语种转写切句 → **SpeechBrain ECAPA-TDNN** 声纹聚类与目标声纹锚点追踪（支持零 GPU 毫秒级重筛及 VPS 本地 `ffmpeg` 兜底），一键拼合 6–15s 干声入库（`voc_*`）或跨集累积追加至 LoRA 训练集。
- **两层工作流工坊（Library + Workspace）**：清晰解耦 `WorkflowLibraryManager`（搜索、分类筛选、我的工作流卡片管理、派生/隐藏官方精选模板）与 `WorkflowWorkspace`（桌面端 `@xyflow/react` 节点连线画布，`<1024px` 移动端自动切换分步卡片流 + 底部抽屉，支持 `prompt_transform` / `generate_text` 节点）。
- **100x 持久化 SQLite 连接池与端口互斥触发器**：事件循环内维护持久化写连接（`WAL` + `synchronous=NORMAL` + `256MB mmap`）与只读连接池，并通过数据库底层触发器（`trg_runtimes_port_excl_ins` / `upd`）与局部唯一索引彻底阻断活跃实例 `comfy_local_port` / `tts_local_port` / `llm_local_port` 端口碰撞。
- **运行时密钥保险箱（`HF_TOKEN` / `CIVITAI_TOKEN`）**：基于纯标准库 `PBKDF2-HMAC-SHA256` + Encrypt-then-MAC 加密落盘（`backend/app/auth/secrets_vault.py`），启动 Colab 时通过受限临时文件 `--secrets-file` 注入环境变量并立即 `unlink` 销毁，绝不进入命令行参数或日志。

</details>

---

## 快速开始

### 环境准备

- **Python 3.12+**（已在 `.python-version` 锁定）与 [`uv`](https://docs.astral.sh/uv/)
- **Node.js 22+** 与 `npm`（用于前端 `frontend/` 类型检查与构建）

### 1. 克隆项目与本地配置（默认 `mock` 模式）

```bash
git clone https://github.com/Shobb-Cinby/Sholab.git
cd Sholab

# 同步 Python 3.12 虚拟环境与全部依赖
uv sync --python 3.12 --all-extras

# 复制环境变量模板（本地开发默认 COLAB_STUDIO_DRIVER_MODE=mock）
cp .env.example .env
```

生成本地 Admin 密码哈希（`scrypt`）与会话密钥并填入 `.env`：

```bash
uv run --python 3.12 python -c "import sys; sys.path.insert(0, 'backend'); from app.auth.crypto import hash_password; print(hash_password('change-me'))"
python3 -c "import secrets; print(secrets.token_urlsafe(32))"
```

### 2. 构建前端并启动控制面

```bash
# 安装前端依赖并构建静态资源至 backend/static/
npm --prefix frontend install
npm --prefix frontend run build

# 启动后端控制面（默认监听 127.0.0.1:39180，回环隧道端口池 39200-39249）
uv run --python 3.12 uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 39180
```

浏览器打开 **`http://127.0.0.1:39180`**，或访问 `GET http://127.0.0.1:39180/healthz` 确认运行状态。

> 前端热更新开发可直接并行运行 `npm --prefix frontend run dev`。

---

## MCP 与智能体联动

[`packages/colab-studio-mcp`](packages/colab-studio-mcp/README.md) 是完全独立的 **JSON-RPC 2.0 MCP stdio 服务包**（仅依赖 `httpx`，零 Studio 后端耦合），采用双层最小权限隔离设计：

| 模式 | 鉴权与网络边界 | 工具数 | 适用场景 |
| :--- | :--- | :---: | :--- |
| **`--mode inference`** | 仅用作用域 `Bearer sk-colab-*`（物理阻断 `/api/admin/*` 返回 `403`）；支持任意 HTTPS 地址 | **12** | 外放对话机器人、共享客户端、隔离 A2A 子节点（含支持 `tools`/`tool_choice`/`top_p`/`stop` 与内联视觉的 `studio_chat`，以及生图/视频/语音/工作流） |
| **`--mode admin`** | 专用最小权限 `operator` 子账号（如 `studio_operator`，`--env-file` `0600`）；默认**强制仅限本机回环** | **30** | 私人本机/VPS 主控 Agent（集群巡检、自动抢卡、显存热换载、GDrive 断点、防风控 Python 闲置算力脚本） |

### 启动独立 MCP 服务

```bash
# 安装独立包
pip install ./packages/colab-studio-mcp

# 1) 外放推理模式（12 工具，仅需作用域 API Key）
COLAB_STUDIO_URL=https://studio.example.com \
COLAB_STUDIO_API_KEY=sk-colab-your-scoped-key \
  colab-studio-mcp --mode inference

# 2) 本机管理员模式（30 工具；~/.config/colab-studio-mcp.env 权限 0600，配置 COLAB_STUDIO_ADMIN_USERNAME=studio_operator）
colab-studio-mcp \
  --mode admin \
  --base-url http://127.0.0.1:39180 \
  --env-file ~/.config/colab-studio-mcp.env
```

### 典型四跳闭环工作流示例

1. **资源巡检与算力复用**：Agent 调用 `studio_list_runtimes` 发现处于空闲状态的 `L4` 实例（`inflight_requests == 0` 且 CPU/RAM 充裕）。
2. **任务断点持久化**：Agent 调用 `studio_save_checkpoint` 将结构化任务状态原子落盘到 `/content/state/agent_checkpoints/<task_id>.json` 并立即通过 Drive API v3 刷入 Google Drive。
3. **优雅显存热换载**：Agent 调用 `studio_switch_workload(runtime_id, target="comfyui", models=[...])` — 后端自动先刷盘 Drive、调用 `/internal/unload` 释放 LLM 显存（保留 NVMe SSD 权重）、原地升级 SSH 隧道拉起 ComfyUI 执行生图。
4. **切回与跨重启续跑**：任务结束或实例经历 `auto_respawn` 重拉后，Agent 调用 `studio_load_checkpoint` 自动从 Google Drive 拉回最新进度并调用 `studio_warmup_llm` 恢复对话服务。

### 开箱即用的客户端与 A2A 模板

完整脱敏接入示例位于 [`examples/`](examples/)：

- **Hermes Agent**（本机 Admin MCP + 隔离 `colab-hub` A2A v1.0 档案 + 运维 Skill）：[`examples/hermes/`](examples/hermes/)
- **Claude Desktop**：[`examples/claude-desktop/claude_desktop_config.example.json`](examples/claude-desktop/claude_desktop_config.example.json)
- **Cherry Studio**：[`examples/cherry-studio/README.md`](examples/cherry-studio/README.md)
- **Open WebUI**：[`examples/open-webui/docker-compose.example.yml`](examples/open-webui/docker-compose.example.yml)

---

## OpenAI 兼容 API 调用

平台同时提供全局聚合路由（`/v1/models`、`/v1/chat/completions`、`/v1/images/generations`、`/v1/images/edits`、`/v1/audio/speech`、`/v1/audio/voices`、`/v1/audio/clone`、`/v1/audio/design`、`/v1/workflows/{id}/run`）与实例直连路由（`/instances/{runtime_id}/v1/*`）。

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:39180/v1",
    api_key="sk-colab-your-api-key",
)

# 1) 流式对话 (SSE Streaming)
stream = client.chat.completions.create(
    model="qwen3-8b-instruct",
    messages=[
        {"role": "system", "content": "你是一位简洁专业的技术架构助手。"},
        {"role": "user", "content": "用三句话总结 SQLite WAL 读写分离的核心优势。"},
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

# 2) 函数/工具调用 (Function / Tool Calling)
tool_resp = client.chat.completions.create(
    model="qwen3-8b-instruct",
    messages=[{"role": "user", "content": "查询东京今天的天气"}],
    tools=[
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "获取指定城市的实时天气",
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

# 3) 视觉多模态内联 Base64 问答（严禁外部 URL，防 SSRF）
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
                {"type": "text", "text": "请描述这张图像的色彩与构图细节。"},
                {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URL}},
            ],
        }
    ],
    max_tokens=256,
)
print(vision_resp.choices[0].message.content)
```

---

## 生产部署

控制面默认仅监听 `127.0.0.1:39180` 与本机回环隧道端口池 `39200-39249`，通过反向代理挂载到你的公网域名：

1. **配置 `/etc/colab-model-studio/env`**（参考 [`.env.example`](.env.example)）：
   - 设置 `COLAB_STUDIO_DRIVER_MODE=real`、`COLAB_STUDIO_COOKIE_SECURE=true` 以及 `COLAB_STUDIO_PUBLIC_BASE_URL=https://studio.example.com`（后端会自动将该域名加入 CORS/CSRF 白名单）；标准 Nginx/Caddy 反代下保持 `COLAB_STUDIO_TRUST_CLOUDFLARE_HEADERS=false`，仅当流量完全经由 Cloudflare / Cloudflare Tunnel 进入时设为 `true`。
2. **使用 systemd 发布与回滚**：
   - 通用部署/回滚脚本：[`deploy/deploy.sh`](deploy/deploy.sh)、[`deploy/rollback.sh`](deploy/rollback.sh)
   - 服务单元模板：[`deploy/colab-model-studio.service`](deploy/colab-model-studio.service)
3. **公网反向代理**：
   - **Caddy**：[`deploy/Caddyfile.example`](deploy/Caddyfile.example)
   - **Cloudflare Tunnel**：[`deploy/cloudflared-colab-studio.yml.example`](deploy/cloudflared-colab-studio.yml.example) + [`deploy/cloudflared-colab-studio.service`](deploy/cloudflared-colab-studio.service)
4. **首次启用真实 Colab GPU 前执行一次性 `gcloud` ADC 授权**：

```bash
su - colabstudio -c "gcloud auth application-default login --no-launch-browser \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory"

su - colabstudio -c "/opt/colab-model-studio/current/.venv/bin/colab --auth adc \
  --config /var/lib/colab-model-studio/colab-cfg/colab.json usage"
```

---

## 项目结构

```text
Sholab/
├── backend/
│   ├── app/                  # FastAPI 控制面、SQLite WAL 连接池、鉴权/密钥保险箱、
│   │                         # Colab 调度、Watchdog 护栏、工作流 DAG 与人声采集引擎
│   ├── static/               # Vite 前端生产构建输出目录（仅保留 .gitkeep）
│   └── tests/                # 单元/集成测试、系统不变量与零依赖收缩属性测试套件
├── frontend/                 # React 19 + TypeScript 5.8 + Tailwind CSS v4 + Vite 6 控制台
├── packages/
│   └── colab-studio-mcp/     # 零后端依赖的独立开源 MCP stdio 服务包
├── colab_templates/          # Colab GPU 常驻脚本（llm_worker、tts_worker、tts_finetune、tts_extract、
│                             # bootstrap_gpu、cms_gdrive_sync、cms_studio_bridge）与 ComfyUI 工作流 JSON
├── examples/                 # Hermes（MCP + A2A）、Claude Desktop、Cherry Studio 与 Open WebUI 接入模板
├── deploy/                   # 通用 Linux VPS 部署/回滚脚本、systemd 单元、Caddy 与 Cloudflared 模板
├── scripts/                  # 前后端 DTO 契约校验、开源防泄漏门禁与 MCP CLI 启动器
├── docs/                     # 架构不变量与里程碑看板（TASK_BOARD.md）
├── .github/                  # GitHub Actions CI 工作流、Issue 与 PR 模板
├── DESIGN.md / PRODUCT.md    # 视觉设计系统（Concentric Warm-Gray & Cobalt Precision v2.0）与产品契约
├── CONTRIBUTING.md           # 贡献指南、开发规范与发版门禁说明
├── SECURITY.md               # 安全架构与漏洞披露策略
└── LICENSE                   # Apache License 2.0 开源许可
```

---

## 质量门禁与测试

每次提交或发布前，请运行与 [`.github/workflows/ci.yml`](.github/workflows/ci.yml) 一致的全部门禁检查：

```bash
# 1. 代码规范与严格类型检查
uv run --python 3.12 ruff check backend colab_templates packages/colab-studio-mcp scripts/
uv run --python 3.12 mypy --strict backend/app packages/colab-studio-mcp/colab_studio_mcp scripts/

# 2. 前后端 API DTO 契约一致性 & 开源防泄漏/LF 行尾校验
PYTHONPATH=backend uv run --python 3.12 python scripts/check_api_contract.py
uv run --python 3.12 python scripts/check_open_source_hygiene.py

# 3. 完整测试套件（单元 + 集成 + 收缩属性与系统不变量测试）
uv run --python 3.12 pytest -v --tb=short backend/tests/

# 4. 前端 TypeScript 检查与生产构建
npm --prefix frontend run typecheck && npm --prefix frontend run build
```

如需精确复现收缩属性测试（`backend/tests/prop_engine.py`）的随机种子反例：

```bash
CMS_PROP_SEED=20261130 uv run --python 3.12 pytest -v backend/tests/test_properties_and_invariants.py
```

---

## 安全规范与防风控护栏

1. **严格鉴权隔离（`INV|AUTH`）**：`/api/admin/*` 仅允许活跃会话 Cookie（`SameSite=Lax`）访问，任何携带 `Authorization: Bearer sk-colab-*` 访问管理接口的请求均返回 `403 Forbidden`；Cookie 写操作强制拦截 `Sec-Fetch-Site: cross-site`、严格校验 `Origin`/`Referer` 白名单并拒绝 `HTTPS` → `HTTP` 协议降级，安全方法（`GET`/`HEAD`/`OPTIONS`）走只读连接池且零 RPM 扣减。
2. **凭据加密与临时注入**：密码采用 `scrypt` 哈希，API Key 仅存 `SHA-256` 哈希，`HF_TOKEN` / `CIVITAI_TOKEN` 经 `PBKDF2-HMAC-SHA256` Encrypt-then-MAC 加密落盘，并以受限临时文件注入 Colab 后即刻 `unlink` 销毁。
3. **SSRF 与 DNS Rebinding 防护**：多模态视觉输入拒绝一切外部 `http(s)://`/`file://` 链接；权重热下载通过 `_PinnedHTTPSConnection` 逐跳锁定已校验公网 IP。
4. **Colab Watchdog 双端静态护栏**：MCP 客户端与后端 API 双重拦截 `rclone`、用户态 FUSE、第三方公网穿透隧道（`cloudflared`/`ngrok`/`frpc`/`tailscale`）及挖矿脚本，守护账号安全。

完整安全策略与漏洞上报方式请参阅 [SECURITY.md](SECURITY.md)。

---

## 参与贡献与开源许可

- 欢迎提交 Issue 与 Pull Request！请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 并了解 [docs/TASK_BOARD.md](docs/TASK_BOARD.md) 中的核心不变量。
- 本项目基于 **[Apache License 2.0](LICENSE)** 协议开源。
