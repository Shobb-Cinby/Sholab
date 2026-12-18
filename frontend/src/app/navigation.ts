import {
  Activity, Cpu, FileCode2, FolderKanban, KeyRound, Layers,
  Mic, Play, Settings, Workflow, type LucideIcon,
} from 'lucide-react';
import type { Permission } from '../types/api';

export type NavGroupId = 'compute' | 'studio' | 'platform';

export interface NavRouteItem {
  id: string;
  path: string;
  label: string;
  shortLabel: string;
  summary: string;
  group: NavGroupId;
  Icon: LucideIcon;
  mobilePrimary?: boolean;
  canAccess: (hasPerm: (p: Permission) => boolean) => boolean;
}

export const NAV_GROUPS: ReadonlyArray<{ id: NavGroupId; label: string }> = [
  { id: 'compute', label: '算力与运维' },
  { id: 'studio', label: '创作与推理' },
  { id: 'platform', label: '模型与平台' },
];

export const NAV_ROUTES: ReadonlyArray<NavRouteItem> = [
  {
    id: 'fleet',
    path: '/fleet',
    label: '算力池与实例',
    shortLabel: '实例',
    summary: '解耦 LLM / ComfyUI 算力池实时负载、显存遥测与实例调度',
    group: 'compute',
    Icon: Cpu,
    mobilePrimary: true,
    canAccess: (has) => has('fleet:read'),
  },
  {
    id: 'notebooks',
    path: '/notebooks',
    label: '笔记本调试台',
    shortLabel: '笔记本',
    summary: '在线编辑并单格运行 Colab 内核脚本、挂载 Google Drive 与同步产出',
    group: 'compute',
    Icon: FileCode2,
    canAccess: (has) => has('fleet:read'),
  },
  {
    id: 'workflows',
    path: '/workflows',
    label: '工作流工坊',
    shortLabel: '工坊',
    summary: '两层工作流库与节点编排画布，支持跨实例解耦调度与对比舞台',
    group: 'studio',
    Icon: Workflow,
    mobilePrimary: true,
    canAccess: (has) => has('playground:use'),
  },
  {
    id: 'voices',
    path: '/voices',
    label: '语音与音色工坊',
    shortLabel: '语音',
    summary: '多语种原生配音、跨语种声音克隆、自然语言文生音色与 LoRA 音色微调',
    group: 'studio',
    Icon: Mic,
    canAccess: (has) => has('playground:use'),
  },
  {
    id: 'playground',
    path: '/playground',
    label: '交互演练场',
    shortLabel: '演练',
    summary: '多模态对话 LLM、文生图、异步视频与语音合成快速演练',
    group: 'studio',
    Icon: Play,
    mobilePrimary: true,
    canAccess: (has) => has('playground:use'),
  },
  {
    id: 'assets',
    path: '/assets',
    label: '媒资资产库',
    shortLabel: '资产',
    summary: '实例实时同步产出、工作流成果与参考素材持久归档',
    group: 'studio',
    Icon: FolderKanban,
    mobilePrimary: true,
    canAccess: (has) => has('playground:use'),
  },
  {
    id: 'runs',
    path: '/runs',
    label: '运行与任务中心',
    shortLabel: '任务',
    summary: '推理任务队列与工作流执行历史状态回溯',
    group: 'studio',
    Icon: Activity,
    canAccess: (has) => has('fleet:read'),
  },
  {
    id: 'models',
    path: '/models',
    label: '模型与每日追踪',
    shortLabel: '模型',
    summary: '模型目录治理、Google Doc 每日追踪候选池与 ComfyUI 节点配置',
    group: 'platform',
    Icon: Layers,
    canAccess: (has) => has('settings:manage'),
  },
  {
    id: 'connect',
    path: '/connect',
    label: 'API 网关与密钥',
    shortLabel: '网关',
    summary: 'OpenAI 兼容外放密钥、运行时密钥保险箱与客户端接入代码',
    group: 'platform',
    Icon: KeyRound,
    canAccess: (has) => has('keys:manage'),
  },
  {
    id: 'settings',
    path: '/settings',
    label: '系统与权限',
    shortLabel: '设置',
    summary: '并发与重试策略、GPU 费率校准、孤儿会话与 RBAC 子账号治理',
    group: 'platform',
    Icon: Settings,
    canAccess: (has) => has('settings:manage') || has('users:manage'),
  },
];

export function findFirstPermittedPath(hasPerm: (p: Permission) => boolean): string | null {
  return NAV_ROUTES.find((r) => r.canAccess(hasPerm))?.path ?? null;
}

export function matchNavRoute(pathname: string): NavRouteItem {
  const normalized = pathname.replace(/\/+$/, '') || '/fleet';
  return (
    NAV_ROUTES.find((r) => normalized === r.path || normalized.startsWith(`${r.path}/`))
    ?? NAV_ROUTES[0]
  );
}
