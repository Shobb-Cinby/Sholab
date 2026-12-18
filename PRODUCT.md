# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Machine learning engineers, creative AI operators, automated MCP agents, and studio team sub-accounts (`owner`, `admin`, `operator`, `viewer`) managing on-demand Google Colab GPU runtimes (`T4`, `L4`, `A100`, `G4`, `H100`), OpenAI-compatible LLM/VLM chat & tool calling, ComfyUI node workflows, and multilingual Text-to-Speech / Voice LoRA pipelines across both desktop workstations (`1024px–1440px+`) and mobile phones (`360px–430px`).

## Product Purpose

Orchestrate ephemeral or auto-respawning Colab GPU runtimes behind an authenticated control plane, OpenAI-compatible gateway (`/v1/*`, `/instances/{id}/v1/*`), and standalone two-tier MCP stdio server (`packages/colab-studio-mcp`), while giving operators single-click access to each instance's live reverse-proxied ComfyUI node canvas (`/comfyui/{id}/`), Voice Studio (`/voices`), pure-Python Google Drive API v3 cold/hot persistence, Hugging Face model catalog curation, scoped API key provisioning, job queues, and RBAC sub-account governance.

## Positioning

A disciplined, telemetry-first GPU orchestration studio built specifically for multi-mode Google Colab workflows (single-model dedicated vs multi-model Co-Host, idle auto-reap vs sticky vs 7×24 CU-floored respawn) with integrated Hugging Face fuzzy catalog search and per-model ComfyUI workflow/custom-node/weight persistence.

## Operating Context

- Desktop operators monitor multiple runtimes, inspect SSE event streams, edit JSON workflows, and run interactive Playground inferences.
- Mobile operators check CU quota, inspect running instances, stop runaway GPUs cleanly with a single confirmation, or launch quick jobs on the go with thumb-ergonomic touch targets (`>= 44px`).
- Live telemetry comes strictly from backend API DTOs (`RuntimeDTO`, `QuotaUsageDTO`, `JobDTO`, `UserDTO`, `ApiKeyDTO`, `CatalogResponseDTO`); unavailable hardware sensors are never fabricated.

## Capabilities and Constraints

- Preserve all backend API contracts (`/api/admin/*`, `/v1/*`, `/comfyui/{runtime_id}/`), RBAC permission checks, `data-testid` hooks, and accessibility attributes.
- Frontend uses React 19 + TypeScript 5.8 + React Router v7 (10 URL routes: `/fleet`, `/notebooks/:id?`, `/workflows/:id?`, `/playground/:mode?`, `/voices/:tab?`, `/assets`, `/runs`, `/models`, `/connect`, `/settings`) + TanStack Query v5 + Tailwind CSS v4 + Lucide icons, bundled into `backend/static/` via Vite 6.
- Visual system follows Concentric Warm-Gray & Cobalt Precision v2.0 (`DESIGN.md`): 8-step warm neutral gray palette, Cobalt `#3157ff` single semantic accent, `Noto Sans SC` + `Geist Mono`, `R20 = R12 + 8px` concentric trays, global `⌘K / Ctrl+K` Command Palette, and default `max_concurrent_gpus = 5` (hot-adjustable `1–10` in Settings).
- Both Light and Dark color schemes are first-class with WCAG AA contrast (`>= 4.5:1` body text, `>= 3:1` UI/icons).
- Zero horizontal overflow at `360px`, `390px`, `768px`, `1024px`, and `1440px`.

## Product Principles

1. **Real telemetry, never decoration**: Display only verified runtime state, VRAM budgets, CU burn rates, ports, `inflight_requests`, and countdowns over a single shared SSE-to-Query bridge (`RealtimeSyncProvider` + `useStudioEventStream`).
2. **Ergonomic across PC and thumb**: Desktop gets a grouped collapsible 240px/68px navigation rail with 40px topbar controls (`⌘K` Command Palette, theme, emergency stop, native account popover); mobile gets a compact 56px header with search/theme/account actions, 4+1 bottom tab bar, `SideDrawer`, and bottom-sheet modals.
3. **Progressive disclosure & decoupled studio clarity**: Keep Workflow Library management (`WorkflowLibraryManager`) cleanly separated from focused node editing & decoupled LLM/ComfyUI readiness execution (`WorkflowWorkspace`), consolidate API Gateway/Secrets/Client Snippets onto `/connect` + singleton `LlmApiConnectDialog`, and keep DTO parity enforced via `scripts/check_api_contract.py`.
4. **Native web primitives first**: `<dialog>.showModal()` with `closedby`, `popover="auto"` with CSS Anchor Positioning, `<details><summary>`, `100dvh`/`100dvw`, CSS logical properties, and `@container` responsive tables.
