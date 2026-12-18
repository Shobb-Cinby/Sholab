import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent } from 'react';
import { useNavigate } from 'react-router';
import { useQuery } from '@tanstack/react-query';
import {
  ArrowRight, AudioLines, Code2, Cpu, Layers, Mic, Moon, PanelLeftClose, Plus, RefreshCw,
  Scissors, Search, Settings, Sparkles, Sun, Workflow, X, type LucideIcon,
} from 'lucide-react';
import { adminClient } from '../api/adminClient';
import { isLlamaServerModel } from '../features/fleet/poolUtils';
import type { CatalogResponseDTO, RuntimeDTO, WorkflowDTO } from '../types/api';
import { NAV_ROUTES } from './navigation';
import { useWorkspaceUI } from './WorkspaceUIContext';

export interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  runtimes: RuntimeDTO[];
  catalog: CatalogResponseDTO | null;
}

interface PaletteItem {
  id: string;
  group: '快捷操作' | '页面导航' | 'GPU 实例' | '工作流工坊' | '模型目录';
  title: string;
  subtitle?: string;
  badge?: string;
  keywords: string;
  Icon: LucideIcon;
  run: () => void;
}

/**
 * Global ⌘K / Ctrl+K Command Palette built on native `<dialog>` (`showModal()`, `closedby="any"`).
 * Zero redundant `role="dialog"` / `aria-modal`, full keyboard navigation (`↑/↓/Enter/Esc`).
 */
export function CommandPalette({ open, onClose, runtimes, catalog }: CommandPaletteProps) {
  const navigate = useNavigate();
  const {
    adminMe, hasPerm, theme, toggleTheme, toggleSidebar,
    openLauncher, openLlmConnectDialog, refreshQuotaManual,
  } = useWorkspaceUI();

  const dialogRef = useRef<HTMLDialogElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);

  const canUseWorkflows = hasPerm('playground:use');
  const { data: workflows = [] } = useQuery<WorkflowDTO[]>({
    queryKey: ['workflows', 'list', 'palette'],
    queryFn: () => adminClient.listWorkflows({ includeHidden: false }),
    enabled: open && canUseWorkflows,
    staleTime: 60_000,
  });

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    dialog.setAttribute('closedby', 'any');
  }, []);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      setQuery('');
      setActiveIndex(0);
      dialog.showModal();
      window.requestAnimationFrame(() => inputRef.current?.focus());
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  const items = useMemo<PaletteItem[]>(() => {
    const list: PaletteItem[] = [];
    const canLaunch = hasPerm('fleet:launch');
    const isViewer = adminMe.role === 'viewer';
    const canWritePlayground = hasPerm('playground:use') && !isViewer;

    // 1. Quick Actions
    if (canLaunch) {
      list.push({
        id: 'act-launch-gpu',
        group: '快捷操作',
        title: '启动新的 GPU 实例',
        subtitle: '打开场景预设双栏向导（LLM / TTS 语音 / ComfyUI / 混部 / 笔记本）',
        badge: '向导',
        keywords: 'launch gpu start tts 启动 实例 新建 语音',
        Icon: Plus,
        run: () => { onClose(); openLauncher(null); },
      });
    }
    if (hasPerm('fleet:read')) {
      list.push({
        id: 'act-refresh-quota',
        group: '快捷操作',
        title: '立即同步 Colab 账号与配额余额',
        subtitle: '实时拉取 CU 余额、燃耗与孤儿会话巡检',
        keywords: 'refresh quota balance cu 同步 刷新 配额 余额',
        Icon: RefreshCw,
        run: () => { onClose(); void refreshQuotaManual(); },
      });
    }
    list.push({
      id: 'act-toggle-theme',
      group: '快捷操作',
      title: theme === 'dark' ? '切换为浅色暖灰主题' : '切换为深色暖曜石主题',
      subtitle: '同步切换控制台与工作流画布明暗配色',
      keywords: 'theme dark light 主题 深色 浅色 暗黑',
      Icon: theme === 'dark' ? Sun : Moon,
      run: () => { onClose(); toggleTheme(); },
    });
    list.push({
      id: 'act-toggle-sidebar',
      group: '快捷操作',
      title: '折叠 / 展开左侧导航栏',
      subtitle: '释放桌面横向画布宽度',
      keywords: 'sidebar rail collapse 侧栏 折叠 专注',
      Icon: PanelLeftClose,
      run: () => { onClose(); toggleSidebar(); },
    });
    if (hasPerm('settings:manage')) {
      list.push({
        id: 'act-slot-limit',
        group: '快捷操作',
        title: '调整并发 GPU 槽位上限 (1–10)',
        subtitle: '前往系统设置热调整并发上限与默认重试策略',
        keywords: 'slots concurrent max gpu 并发 槽位 设置',
        Icon: Settings,
        run: () => { onClose(); navigate('/settings'); },
      });
    }
    if (hasPerm('playground:use')) {
      list.push({
        id: 'act-voice-bank',
        group: '快捷操作',
        title: '打开我的音色库 (Voice Bank)',
        subtitle: '管理克隆 / 设计 / LoRA 专属音色并在 API 与工作流复用',
        badge: '/voices',
        keywords: 'voice bank clone tts dub 音色库 克隆 配音',
        Icon: AudioLines,
        run: () => { onClose(); navigate('/voices/bank'); },
      });
      if (canWritePlayground) {
        list.push({
          id: 'act-voice-finetune',
          group: '快捷操作',
          title: '发起专属音色 LoRA 微调训练',
          subtitle: '上传多段干声样本在 Colab GPU 上训练 Qwen3-TTS / VoxCPM2 LoRA',
          badge: 'LoRA',
          keywords: 'voice lora finetune train 音色 微调 训练',
          Icon: Sparkles,
          run: () => { onClose(); navigate('/voices/finetune'); },
        });
        list.push({
          id: 'act-voice-extract',
          group: '快捷操作',
          title: '从多人视频 / 影视提取角色音色',
          subtitle: 'BS-RoFormer 去配乐去混响 + 声纹聚类 + 目标锚点跨集追踪 + 一键克隆/LoRA',
          badge: '采集',
          keywords: 'extract movie video speaker diarization roformer demucs 影视 多人 视频 分离 提取 采集 角色',
          Icon: Scissors,
          run: () => { onClose(); navigate('/voices/extract'); },
        });
        list.push({
          id: 'act-voice-dub',
          group: '快捷操作',
          title: '多语种实时配音 / 声音克隆 / 音色设计',
          subtitle: '支持 EN/ES/DE/FR/PT/ZH 等多语种配音与发音调优',
          badge: 'TTS',
          keywords: 'tts speech clone design en es de fr pt 语音 配音 克隆 设计',
          Icon: Mic,
          run: () => { onClose(); navigate('/voices/bench'); },
        });
      }
    }
    if (hasPerm('keys:manage') || canWritePlayground) {
      list.push({
        id: 'act-llm-api-connect',
        group: '快捷操作',
        title: '打开 OpenAI / LLM API 接入代码生成器',
        subtitle: '一键复制 Python SDK / cURL / 第三方客户端配置',
        keywords: 'openai api connect sdk curl 接入 密钥 网关',
        Icon: Code2,
        run: () => { onClose(); openLlmConnectDialog(); },
      });
    }

    // 2. Navigation Routes
    for (const r of NAV_ROUTES) {
      if (!r.canAccess(hasPerm)) continue;
      list.push({
        id: `nav-${r.id}`,
        group: '页面导航',
        title: r.label,
        subtitle: r.summary,
        badge: r.path,
        keywords: `${r.label} ${r.shortLabel} ${r.path} ${r.summary}`,
        Icon: r.Icon,
        run: () => { onClose(); navigate(r.path); },
      });
    }

    // 3. Runtimes
    for (const rt of runtimes) {
      const title = rt.label?.trim() || `实例 #${rt.id.slice(-6)}`;
      list.push({
        id: `rt-${rt.id}`,
        group: 'GPU 实例',
        title: `${title} (${rt.gpu_type})`,
        subtitle: `${rt.status} · ${rt.cu_per_hour.toFixed(2)} CU/hr · ${rt.models.join(', ') || '纯净 ComfyUI'}`,
        badge: `#${rt.id.slice(-6)}`,
        keywords: `${title} ${rt.id} ${rt.gpu_type} ${rt.status} ${rt.models.join(' ')}`,
        Icon: Cpu,
        run: () => {
          onClose();
          if (rt.launch_mode === 'notebook' && rt.status === 'ready') {
            navigate(`/notebooks/${encodeURIComponent(rt.id)}`);
          } else {
            navigate('/fleet');
          }
        },
      });
    }

    // 4. Workflows
    for (const wf of workflows.slice(0, 30)) {
      list.push({
        id: `wf-${wf.id}`,
        group: '工作流工坊',
        title: wf.name,
        subtitle: wf.description || `${wf.category} · v${wf.version}`,
        badge: wf.is_builtin ? '官方' : `v${wf.version}`,
        keywords: `${wf.name} ${wf.id} ${wf.description} ${wf.category} ${wf.required_models.join(' ')}`,
        Icon: Workflow,
        run: () => { onClose(); navigate(`/workflows/${encodeURIComponent(wf.id)}`); },
      });
    }

    // 5. Catalog Models (1-click launch)
    for (const m of catalog?.models ?? []) {
      const defaultGpu = m.compatible_gpus.includes('L4') && m.kind === 'chat'
        ? 'L4'
        : (m.compatible_gpus[0] ?? 'L4');
      list.push({
        id: `model-${m.id}`,
        group: '模型目录',
        title: m.display_name,
        subtitle: `${m.id} · ${m.vram_gb}GB · ${m.compatible_gpus.join('/')}${isLlamaServerModel(m) ? ' · llama-server' : ''}`,
        badge: canLaunch ? `启动 ${defaultGpu}` : m.kind,
        keywords: `${m.display_name} ${m.id} ${m.kind} ${m.engine} ${m.precision} ${m.hf_repo ?? ''}`,
        Icon: Layers,
        run: () => {
          onClose();
          if (canLaunch) {
            openLauncher({
              gpuType: defaultGpu,
              models: [m.id],
              instanceMode: 'single',
              keepAlivePolicy: m.kind === 'chat' ? 'manual_sticky' : 'idle_reap',
              label: m.display_name,
            });
          } else {
            navigate('/models');
          }
        },
      });
    }

    return list;
  }, [
    adminMe.role, hasPerm, theme, runtimes, workflows, catalog,
    onClose, openLauncher, openLlmConnectDialog, refreshQuotaManual, toggleTheme, toggleSidebar, navigate,
  ]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) {
      // Show top quick actions + nav + active runtimes + top 4 workflows when query is empty
      const actions = items.filter((i) => i.group === '快捷操作').slice(0, 5);
      const navs = items.filter((i) => i.group === '页面导航');
      const rts = items.filter((i) => i.group === 'GPU 实例').slice(0, 4);
      const wfs = items.filter((i) => i.group === '工作流工坊').slice(0, 4);
      return [...actions, ...rts, ...wfs, ...navs];
    }
    const tokens = q.split(/\s+/).filter(Boolean);
    return items
      .filter((item) => {
        const hay = `${item.title} ${item.subtitle ?? ''} ${item.keywords}`.toLowerCase();
        return tokens.every((tok) => hay.includes(tok));
      })
      .slice(0, 32);
  }, [items, query]);

  useEffect(() => {
    setActiveIndex(0);
  }, [query, open]);

  const grouped = useMemo(() => {
    const order: PaletteItem['group'][] = ['快捷操作', 'GPU 实例', '工作流工坊', '模型目录', '页面导航'];
    const buckets: Array<{ group: PaletteItem['group']; items: Array<{ item: PaletteItem; flatIndex: number }> }> = [];
    let flatIdx = 0;
    for (const grp of order) {
      const matched = filtered.filter((i) => i.group === grp);
      if (matched.length === 0) continue;
      buckets.push({
        group: grp,
        items: matched.map((item) => ({ item, flatIndex: flatIdx++ })),
      });
    }
    return buckets;
  }, [filtered]);

  const flatOrdered = useMemo(() => grouped.flatMap((g) => g.items.map((x) => x.item)), [grouped]);

  const handleKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      if (flatOrdered.length > 0) setActiveIndex((prev) => (prev + 1) % flatOrdered.length);
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      if (flatOrdered.length > 0) setActiveIndex((prev) => (prev - 1 + flatOrdered.length) % flatOrdered.length);
    } else if (e.key === 'Enter') {
      e.preventDefault();
      const target = flatOrdered[activeIndex];
      if (target) target.run();
    } else if (e.key === 'Escape') {
      e.preventDefault();
      onClose();
    }
  };

  const handleBackdropClick = (e: MouseEvent<HTMLDialogElement>) => {
    if ('closedBy' in HTMLDialogElement.prototype) return;
    if (e.target !== e.currentTarget) return;
    const r = e.currentTarget.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) {
      e.currentTarget.close('dismiss');
    }
  };

  return (
    <dialog
      ref={dialogRef}
      aria-label="全局快速跳转与命令面板"
      data-testid="command-palette-dialog"
      className="cms-palette"
      onClose={onClose}
      onClick={handleBackdropClick}
    >
      <div className="cms-palette-bar flex items-center gap-2.5 px-4 py-3">
        <Search size={17} strokeWidth={1.85} style={{ color: 'var(--icon-muted)' }} aria-hidden="true" />
        <input
          ref={inputRef}
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="搜索页面、GPU 实例、工作流、模型或快捷指令…"
          aria-label="命令面板搜索"
          data-testid="command-palette-input"
          className="cms-palette-input min-w-0 flex-1 border-0 bg-transparent text-sm outline-none"
          style={{ color: 'var(--text-primary)', caretColor: 'var(--accent)' }}
        />
        <kbd className="hidden rounded-md border px-1.5 py-0.5 font-mono-data text-[11px] sm:inline-block" style={{ backgroundColor: 'var(--bg-tray)', borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}>
          ESC
        </kbd>
        <button type="button" onClick={onClose} aria-label="关闭命令面板" className="cms-btn cms-btn-ghost cms-btn-sm">
          <X size={15} aria-hidden="true" />
        </button>
      </div>

      <div className="cms-dialog-body max-h-[60dvh] space-y-3 p-2.5" role="listbox" aria-label="匹配命令列表">
        {grouped.length === 0 ? (
          <div className="py-10 text-center text-xs" style={{ color: 'var(--text-muted)' }}>
            未找到匹配「{query}」的页面、实例、工作流或模型。
          </div>
        ) : (
          grouped.map((sec) => (
            <div key={sec.group} className="space-y-1">
              <div className="px-2.5 pt-1 text-[11px] font-semibold" style={{ color: 'var(--text-muted)' }}>
                {sec.group}
              </div>
              {sec.items.map(({ item, flatIndex }) => {
                const Icon = item.Icon;
                const active = flatIndex === activeIndex;
                return (
                  <button
                    key={item.id}
                    type="button"
                    role="option"
                    aria-selected={active}
                    data-testid={`palette-item-${item.id}`}
                    onMouseEnter={() => setActiveIndex(flatIndex)}
                    onClick={item.run}
                    className="flex w-full cursor-pointer items-center justify-between gap-3 rounded-xl border-0 px-3 py-2.5 text-left transition-colors"
                    style={{
                      backgroundColor: active ? 'var(--accent-soft-bg)' : 'transparent',
                      color: 'var(--text-primary)',
                    }}
                  >
                    <span className="flex min-w-0 items-center gap-2.5">
                      <span
                        className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg"
                        style={{
                          backgroundColor: active ? 'var(--accent)' : 'var(--bg-tray)',
                          color: active ? '#ffffff' : 'var(--text-secondary)',
                        }}
                        aria-hidden="true"
                      >
                        <Icon size={15} strokeWidth={1.8} />
                      </span>
                      <span className="min-w-0">
                        <span className="block truncate text-[13px] font-semibold">{item.title}</span>
                        {item.subtitle && (
                          <span className="block truncate text-[11px]" style={{ color: 'var(--text-muted)' }}>{item.subtitle}</span>
                        )}
                      </span>
                    </span>
                    <span className="flex shrink-0 items-center gap-2">
                      {item.badge && (
                        <span className="cms-badge cms-badge-neutral font-mono-data text-[10px]">{item.badge}</span>
                      )}
                      {active && <ArrowRight size={13} style={{ color: 'var(--accent)' }} aria-hidden="true" />}
                    </span>
                  </button>
                );
              })}
            </div>
          ))
        )}
      </div>

      <div className="flex items-center justify-between gap-2 px-4 py-2 text-[11px]" style={{ backgroundColor: 'var(--bg-tray)', borderBlockStart: '1px solid var(--border-subtle)', color: 'var(--text-muted)' }}>
        <span className="font-mono-data">↑↓ 选择 · Enter 执行 · Esc 关闭</span>
        <span className="font-mono-data">{flatOrdered.length} 项匹配</span>
      </div>
    </dialog>
  );
}
