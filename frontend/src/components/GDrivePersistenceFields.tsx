import { useId } from 'react';
import { FolderGit2, HardDrive } from 'lucide-react';
import type { GDriveSyncDir } from '../types/api';

export const GDRIVE_SYNC_GROUPS: ReadonlyArray<{
  id: string;
  label: string;
  desc: string;
  dirs: readonly GDriveSyncDir[];
}> = [
  { id: 'outputs_ws', label: '生成产出、训练与工作区 (outputs + workspace)', desc: '生图视频产出、微调进度检查点与工作区每 35s 自动增量同步回 Drive', dirs: ['outputs', 'workspace'] },
  { id: 'comfy_user', label: 'ComfyUI 用户工作流与设置 (comfy_user)', desc: '画布保存的 JSON 工作流与界面配置持久化，重拉实例自动恢复', dirs: ['comfy_user'] },
  { id: 'models_hf', label: '冷热模型仓与 HF 自动分类备份 (models + hf_cache)', desc: 'HF 下载的模型自动按 comfyui/llm/tts 与作者/仓库分文件夹备份，重拉秒拉免重下', dirs: ['models', 'hf_cache'] },
  { id: 'custom_nodes', label: '自定义节点快照 (custom_nodes)', desc: 'ComfyUI 扩展节点单包快照秒拉与依赖自动补齐', dirs: ['custom_nodes'] },
];

export interface GDrivePersistenceFieldsProps {
  gdriveEnabled: boolean;
  onGdriveEnabledChange: (next: boolean) => void;
  gdriveFolder: string;
  onGdriveFolderChange: (next: string) => void;
  gdriveSyncDirs: GDriveSyncDir[];
  onGdriveSyncDirsChange: (next: GDriveSyncDir[]) => void;
  syncOutputsToVps: boolean;
  onSyncOutputsToVpsChange: (next: boolean) => void;
  compact?: boolean;
}

export function GDrivePersistenceFields({
  gdriveEnabled,
  onGdriveEnabledChange,
  gdriveFolder,
  onGdriveFolderChange,
  gdriveSyncDirs,
  onGdriveSyncDirsChange,
  syncOutputsToVps,
  onSyncOutputsToVpsChange,
  compact = false,
}: GDrivePersistenceFieldsProps) {
  const baseId = useId();
  const folderInputId = `${baseId}-gdrive-folder`;
  const activeSet = new Set(gdriveSyncDirs);

  const toggleGroup = (dirs: readonly GDriveSyncDir[], checked: boolean) => {
    const next = new Set(gdriveSyncDirs);
    for (const d of dirs) {
      if (checked) next.add(d);
      else next.delete(d);
    }
    onGdriveSyncDirsChange([...next]);
  };

  return (
    <fieldset className="m-0 space-y-2.5 rounded-lg p-3" style={{ backgroundColor: 'var(--bg-subtle)', border: '1px solid var(--border-subtle)' }}>
      <legend className="flex items-center gap-1.5 px-1 text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
        <FolderGit2 size={15} strokeWidth={1.75} aria-hidden="true" />
        <span>Google Drive 自定义目录持久化与双写同步</span>
      </legend>

      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <label className="cms-card-inset flex cursor-pointer items-start gap-2.5 px-3 py-2 text-xs">
          <input
            type="checkbox"
            checked={gdriveEnabled}
            onChange={(e) => onGdriveEnabledChange(e.target.checked)}
            className="mt-0.5 shrink-0"
          />
          <span className="min-w-0">
            <span className="block font-semibold" style={{ color: 'var(--text-primary)' }}>启用 Google Drive 冷热仓库持久化</span>
            <span className="block" style={{ color: 'var(--text-secondary)' }}>零 rclone / 零 FUSE：热推理跑本地 SSD，HF 模型自动按类型/仓库分目录备份，自定义 OAuth 可 24h 免授权续跑</span>
          </span>
        </label>

        <label className="cms-card-inset flex cursor-pointer items-start gap-2.5 px-3 py-2 text-xs">
          <input
            type="checkbox"
            checked={syncOutputsToVps}
            onChange={(e) => onSyncOutputsToVpsChange(e.target.checked)}
            className="mt-0.5 shrink-0"
          />
          <span className="min-w-0">
            <span className="block font-semibold" style={{ color: 'var(--text-primary)' }}>实时同步产出至 VPS 资产库</span>
            <span className="block" style={{ color: 'var(--text-secondary)' }}>仅增量回传本实例新产出并自动防重，跳过网盘历史文件</span>
          </span>
        </label>
      </div>

      {gdriveEnabled && (
        <div className="space-y-2.5 pt-1">
          <div className="flex flex-col gap-1">
            <label htmlFor={folderInputId} className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
              Google Drive 自定义目标文件夹（位于 MyDrive/ 下，支持多级相对路径）
            </label>
            <div className="flex items-center gap-1.5">
              <span className="font-mono-data shrink-0 text-xs" style={{ color: 'var(--text-muted)' }}>MyDrive/</span>
              <input
                id={folderInputId}
                type="text"
                className="cms-input font-mono-data min-w-0 flex-1"
                maxLength={180}
                value={gdriveFolder}
                onChange={(e) => onGdriveFolderChange(e.target.value)}
                placeholder="ColabStudio"
              />
            </div>
          </div>

          <div className={compact ? 'grid grid-cols-1 gap-1.5 sm:grid-cols-2' : 'grid grid-cols-1 gap-2 sm:grid-cols-2'}>
            {GDRIVE_SYNC_GROUPS.map((grp) => {
              const matchedCount = grp.dirs.filter((d) => activeSet.has(d)).length;
              const checked = matchedCount === grp.dirs.length;
              const indeterminate = matchedCount > 0 && matchedCount < grp.dirs.length;
              return (
                <label
                  key={grp.id}
                  className="cms-card-inset flex cursor-pointer items-start gap-2 px-2.5 py-2 text-xs"
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    ref={(el) => { if (el) el.indeterminate = indeterminate; }}
                    onChange={(e) => toggleGroup(grp.dirs, indeterminate ? true : e.target.checked)}
                    className="mt-0.5 shrink-0"
                  />
                  <span className="min-w-0">
                    <span className="flex items-center gap-1 font-medium" style={{ color: 'var(--text-primary)' }}>
                      <HardDrive size={12} className="shrink-0" aria-hidden="true" />
                      <span className="truncate">{grp.label}</span>
                      {indeterminate && (
                        <span className="cms-badge cms-badge-info shrink-0 text-[10px]">部分</span>
                      )}
                    </span>
                    {!compact && <span className="block text-[11px]" style={{ color: 'var(--text-secondary)' }}>{grp.desc}</span>}
                  </span>
                </label>
              );
            })}
          </div>
        </div>
      )}
    </fieldset>
  );
}
