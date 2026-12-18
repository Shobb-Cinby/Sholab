import { useCallback, useEffect, useMemo, useState } from 'react';
import { adminClient } from '../../api/adminClient';
import { useStudioEventStream } from '../../hooks/useStudioEventStream';
import type { LauncherPreset } from '../GpuLauncherDialog';
import { ModalSheet } from '../ui/ModalSheet';
import type { CatalogResponseDTO, RuntimeDTO, StudioAssetDTO, WorkflowDTO, WorkflowSpecDTO } from '../../types/api';
import type { AssetMutationDetail } from './AssetLibraryView';
import type { OpenModelsDialogRequest } from '../../app/WorkspaceUIContext';
import { WorkflowApiPublishPanel } from './WorkflowApiPublishPanel';
import { WorkflowLibraryManager } from './WorkflowLibraryManager';
import { WorkflowWorkspace } from './WorkflowWorkspace';

export interface WorkflowStudioViewProps {
  runtimes: RuntimeDTO[];
  catalog: CatalogResponseDTO | null;
  canReadFleet?: boolean;
  canLaunch: boolean;
  canManageSettings: boolean;
  canManageKeys?: boolean;
  isViewer: boolean;
  selectedWorkflowId?: string | null;
  initialRunId?: string | null;
  focusMode?: boolean;
  onToggleFocusMode?: () => void;
  onSelectWorkflowId?: (id: string | null) => void;
  preAttachedAsset?: StudioAssetDTO | null;
  onClearPreAttachedAsset?: () => void;
  onJobCreated?: () => void | Promise<void>;
  assetRefreshSignal?: number;
  onAssetsMutated?: (detail?: AssetMutationDetail) => void;
  onOpenLauncherPreset: (preset: LauncherPreset) => void;
  onOpenModelsDialog?: (req?: OpenModelsDialogRequest) => void;
}

/** Two-Tier Workflow Studio: Library Manager (default) <-> Focused Workspace. */
export function WorkflowStudioView({
  runtimes, catalog, canReadFleet = true, canLaunch, canManageSettings, canManageKeys = false,
  isViewer, selectedWorkflowId, initialRunId, focusMode, onToggleFocusMode, onSelectWorkflowId, preAttachedAsset, onClearPreAttachedAsset, onJobCreated,
  assetRefreshSignal = 0, onAssetsMutated, onOpenLauncherPreset, onOpenModelsDialog,
}: WorkflowStudioViewProps) {
  const [workflows, setWorkflows] = useState<WorkflowDTO[]>([]);
  const [assets, setAssets] = useState<StudioAssetDTO[]>([]);
  const [loading, setLoading] = useState(false);
  const [includeHidden, setIncludeHidden] = useState(false);
  const [internalOpenWorkflowId, setInternalOpenWorkflowId] = useState<string | null>(null);
  const isControlled = selectedWorkflowId !== undefined && typeof onSelectWorkflowId === 'function';
  const openWorkflowId = isControlled ? selectedWorkflowId : internalOpenWorkflowId;
  const setOpenWorkflowId = useCallback((next: string | null) => {
    if (isControlled) onSelectWorkflowId(next);
    else setInternalOpenWorkflowId(next);
  }, [isControlled, onSelectWorkflowId]);
  const [autoRunOnOpen, setAutoRunOnOpen] = useState(false);
  const [publishModal, setPublishModal] = useState<{
    workflow: WorkflowDTO;
    inputs: Record<string, unknown>;
    dirtySpec?: WorkflowSpecDTO | null;
  } | null>(null);
  const [publishing, setPublishing] = useState(false);

  const loadWorkflows = useCallback(async () => {
    setLoading(true);
    try { setWorkflows(await adminClient.listWorkflows({ includeHidden })); }
    catch { /* keep previous */ }
    finally { setLoading(false); }
  }, [includeHidden]);

  const loadAssets = useCallback(async () => {
    try { setAssets((await adminClient.listAssets({ limit: 80 })).items); }
    catch { /* non-fatal */ }
  }, []);

  useEffect(() => { void loadWorkflows(); }, [loadWorkflows]);
  useEffect(() => { void loadAssets(); }, [loadAssets, assetRefreshSignal]);
  useStudioEventStream(['workflow.created', 'workflow.updated', 'workflow.deleted'], () => { void loadWorkflows(); }, canReadFleet);

  const activeWorkflow = useMemo(() => workflows.find((w) => w.id === openWorkflowId) ?? null, [workflows, openWorkflowId]);

  const handleTogglePublish = async () => {
    if (!publishModal || publishing) return;
    setPublishing(true);
    try {
      if (publishModal.dirtySpec && !publishModal.workflow.is_builtin && !isViewer) {
        const saved = await adminClient.updateWorkflow(publishModal.workflow.id, { spec: publishModal.dirtySpec });
        setWorkflows((prev) => prev.map((w) => (w.id === saved.id ? saved : w)));
      }
      const updated = await adminClient.publishWorkflow(publishModal.workflow.id, !publishModal.workflow.is_published);
      setWorkflows((prev) => prev.map((w) => (w.id === updated.id ? updated : w)));
      setPublishModal((prev) => (
        prev
          ? {
            ...prev,
            dirtySpec: null,
            workflow: {
              ...updated,
              spec: prev.dirtySpec ? updated.spec : prev.workflow.spec,
              required_models: prev.dirtySpec ? updated.required_models : prev.workflow.required_models,
            },
          }
          : null
      ));
    } finally { setPublishing(false); }
  };

  return (
    <>
      {activeWorkflow ? (
        <WorkflowWorkspace
          workflow={activeWorkflow} runtimes={runtimes} catalog={catalog} assets={assets}
          canReadFleet={canReadFleet} canLaunch={canLaunch} isViewer={isViewer} autoRun={autoRunOnOpen}
          initialRunId={initialRunId} focusMode={focusMode} onToggleFocusMode={onToggleFocusMode}
          preAttachedAsset={preAttachedAsset} onClearPreAttachedAsset={onClearPreAttachedAsset}
          onBack={() => { setOpenWorkflowId(null); setAutoRunOnOpen(false); }}
          onOpenPublish={(wf, inputs, dirtySpec) => setPublishModal({ workflow: wf, inputs, dirtySpec: dirtySpec ?? null })}
          onWorkflowUpdated={(wf) => setWorkflows((prev) => prev.map((w) => (w.id === wf.id ? wf : w)))}
          onWorkflowDeleted={(id) => { setWorkflows((prev) => prev.filter((w) => w.id !== id)); setOpenWorkflowId(null); }}
          onWorkflowCloned={(wf) => { setWorkflows((prev) => [wf, ...prev.filter((w) => w.id !== wf.id)]); setOpenWorkflowId(wf.id); setAutoRunOnOpen(false); }}
          onJobCreated={onJobCreated}
          onAssetsMutated={() => { void loadAssets(); onAssetsMutated?.(); }}
          onOpenLauncherPreset={onOpenLauncherPreset}
          onOpenModelsDialog={onOpenModelsDialog}
        />
      ) : (
        <WorkflowLibraryManager
          workflows={workflows} loading={loading} catalog={catalog} isViewer={isViewer}
          includeHidden={includeHidden} onIncludeHiddenChange={setIncludeHidden} onRefresh={loadWorkflows}
          onOpenWorkflow={(wf, quickRun = false) => { setOpenWorkflowId(wf.id); setAutoRunOnOpen(quickRun); }}
          onOpenPublish={(wf) => setPublishModal({ workflow: wf, inputs: {} })}
          onWorkflowsChanged={async (updated) => {
            if (updated) setWorkflows((prev) => (prev.some((w) => w.id === updated.id) ? prev.map((w) => (w.id === updated.id ? updated : w)) : [updated, ...prev]));
            else await loadWorkflows();
          }}
        />
      )}

      <ModalSheet
        open={Boolean(publishModal)} size="wide" testId="workflow-publish-dialog"
        busy={publishing}
        title={publishModal ? `API 发布设置：${publishModal.workflow.name}` : 'API 发布设置'}
        onClose={() => { if (!publishing) setPublishModal(null); }}
      >
        {publishModal && (
          <WorkflowApiPublishPanel
            workflow={publishModal.workflow} inputValues={publishModal.inputs}
            canManageSettings={canManageSettings} canManageKeys={canManageKeys}
            publishing={publishing} onTogglePublish={handleTogglePublish}
          />
        )}
      </ModalSheet>
    </>
  );
}
