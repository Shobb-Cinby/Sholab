---
name: Concentric Warm-Gray & Cobalt Precision (同心暖灰与钴蓝精密工作台)
version: "2.0"
mode: operate
---

# Colab Model Studio — Design System & Implementation Contract (v2.0)

## 1. Visual World: Concentric Warm-Gray & Cobalt Precision (Operate Mode)

Synthesized from the **4 Rules × 4 Components** dashboard system, `design-taste-frontend` anti-slop discipline, `ui-ux-pro-max` usability standards, and `modern-web-guidance` native web primitives:

- **Zero AI-slop rules**: No violet/purple/lavender accents or gradients, no neon halos, no eyebrow kickers above headings, no emoji icons (Lucide SVG icons only, uniform stroke), no decorative glassmorphism blur, no colored thick left/right border strips on rounded cards, no gradient text, no fake hardware telemetry.
- **Rule 1 — Unified Spacing Scale**: All spacing (`gap`, `padding`, `margin`) adheres strictly to **`4 / 8 / 12 / 16 / 24 / 32 px`** (`--sp-1` through `--sp-8`).
  - Concentric tray outer padding: `8px`; inner elevated card padding: `16px`; title-to-KPI value: `16px`; inner card to tray footer: `12px`; desktop card-to-card & section gap: `24px` (`16px` on compact mobile).
- **Rule 2 — Dual Typography Roles**:
  - **UI Sans (`--font-sans` / `--font-display`)**: `"Noto Sans SC", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", system-ui, -apple-system, sans-serif` — clean legibility for Chinese/English interface labels and prose.
  - **Numeric & Telemetry Mono (`--font-mono`)**: `"Geist Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace` with `font-variant-numeric: tabular-nums` — mandatory for all KPI figures, VRAM, CU rates, ports, timestamps, IDs, percentages, and table numeric columns (**right-aligned** in lists/tables).
- **Rule 3 — 8-Step Warm Gray Scale + One Cobalt Accent + Strict Semantics**:
  - 90–95% of every screen stays neutral warm gray; **exactly one brand accent (`#3157ff` Light / `#4f70ff` Dark)** highlights primary actions, active navigation, and focal data series.
  - Semantic green/red/amber are reserved **exclusively** for real operational state (gain/ready, error/burn alert, warning/auth required) — never decorative multi-color tags.
  - Contrast floor: body text `>= 4.5:1`, large text & UI controls `>= 3:1` in **both Light and Dark** modes.
- **Rule 4 — Shared Alignment Edges & Concentric Radius Formula**:
  - **Concentric Formula**: `Outer Radius = Inner Radius + Outer Padding` → **`R20 = R12 + 8px`** (`.cms-tray` `20px` wrapping `.cms-tray-inner` `12px` with `8px` tray padding).
  - **Sidebar Anatomy (Component 1)**: `240px` expanded / `64px` collapsed icon rail; grouped by domain (`算力与运维` / `创作与推理` / `模型与平台`); every nav link strictly **`40px` tall**, `12px` start padding + `20px` icon + `12px` gap + label so icons and labels share razor-straight vertical alignment lines.
  - **Page Header & Topbar Alignment**: Topbar controls unified at **`40px` height** (`44px` on mobile/coarse pointers); page title shares a horizontal centerline with right-side controls and shares the exact left alignment edge with the first KPI tray card and `2/3 + 1/3` content section below.

---

## 2. Locked CSS Custom Properties (`frontend/src/index.css`)

### Light Mode (Default / `html[data-theme="light"]`)
- **8-Step Warm Gray Scale**:
  - `--gray-0` / `--bg-surface`: `#ffffff` (Inner elevated cards, inputs, dialogs)
  - `--gray-50` / `--bg-canvas`: `#fafaf8` (Main page canvas)
  - `--gray-100` / `--bg-tray` / `--bg-rail` / `--bg-subtle`: `#f3f2ef` (Concentric outer tray, sidebar rail, inset cells)
  - `--gray-200` / `--border-subtle`: `#e5e3df` (Hairline borders, dashed chart gridlines)
  - `--gray-300` / `--border-strong`: `#bdbbb6` (Input borders, strong dividers, muted bar fills)
  - `--gray-500` / `--text-muted`: `#6e6c68` (WCAG AA `>= 4.8:1` muted labels/meta on `#ffffff` & `#fafaf8`; `#8a8884` reserved for non-text icons/strokes `--icon-muted`)
  - `--gray-700` / `--text-secondary`: `#464542` (Secondary UI copy)
  - `--gray-900` / `--text-primary`: `#151514` (Primary ink & baseline series)
- **Single Brand Accent (Cobalt)**:
  - `--accent`: `#3157ff`
  - `--accent-hover`: `#2445db`
  - `--accent-text`: `#ffffff`
  - `--accent-soft-bg`: `#eef2ff`
  - `--accent-soft-text`: `#2445db`
- **Strict Semantic Tokens**:
  - Success / Gain: `--success-solid: #15803d`, `--success-bg: #ecfdf3`, `--success-text: #15803d`, `--success-border: #bbf7d0`
  - Danger / Loss: `--danger-solid: #be123c`, `--danger-bg: #fff1f2`, `--danger-text: #be123c`, `--danger-border: #fecdd3`
  - Warning / Pending: `--warning-solid: #b45309`, `--warning-bg: #fefce8`, `--warning-text: #a16207`, `--warning-border: #fde68a`

### Dark Mode (`html[data-theme="dark"]` / `prefers-color-scheme: dark`)
- **Warm Obsidian Scale**:
  - `--bg-surface`: `#1c1b1a`
  - `--bg-canvas`: `#111110`
  - `--bg-tray` / `--bg-rail`: `#161614`
  - `--bg-subtle`: `#22211f`
  - `--bg-hover`: `#2b2a27`
  - `--border-subtle`: `#2c2b28`
  - `--border-strong`: `#42403c`
  - `--text-primary`: `#f5f4f0`
  - `--text-secondary`: `#c2bfb8`
  - `--text-muted`: `#96938c`
  - `--accent`: `#4f70ff` (`--accent-hover: #6482ff`, `--accent-soft-bg: rgba(79, 112, 255, 0.16)`, `--accent-soft-text: #9eb4ff`)

---

## 3. Core Component Primitives & Motion Layer

1. **Concentric Tray (`TrayCard`)**: `.cms-tray` (`border-radius: 20px; padding: 8px; background: var(--bg-tray)`) → `.cms-tray-inner` (`border-radius: 12px; padding: 16px; background: var(--bg-surface)`) + optional `.cms-tray-footer` (`12px` rhythm).
2. **KPI Slot Variants**: One standardized KPI tray template with 4 real-telemetry right-hand slots: mini sparkline, mini bar chart (warm gray + cobalt highlight bar), badge cluster, and SVG progress ring.
3. **2/3 + 1/3 Analytical Split & Mix Bar**: Primary operational view occupies `2/3` (`lg:col-span-8`), complementary composition / stacked ratio bar + single high-priority action insight occupies `1/3` (`lg:col-span-4`).
4. **Navigation & Routing**: Semantic `<nav>` + `<NavLink aria-current="page">` (never `role="tablist"` for page navigation), first-focusable `.cms-skip-link`, `240px`/`64px` collapsible desktop rail, mobile 5-slot bottom bar (`实例 / 工坊 / 演练 / 资产 / 更多`).
5. **Overlays & Responsive Tables**: Native `<dialog>.showModal()` (`ModalSheet` + right-side `SideDrawer` + `⌘K` `CommandPalette`) with `overscroll-behavior: contain`, `popover="auto"` `ActionMenu`, `@container (width < 640px)` responsive card tables.
6. **Tactile Micro-Interactions (`design-taste-frontend`)**: `--ease: cubic-bezier(0.2, 0.8, 0.2, 1)`, hover `150ms` in / `120ms` out, press `90ms`; fine-pointer buttons step `-1px` on hover and `+1px scale(0.985)` on press; interactive cards lift `-2px`; instant crisp `2px` focus ring (`outline-offset: 2px`); zero scroll-reveal fades; full `prefers-reduced-motion: reduce` support.
