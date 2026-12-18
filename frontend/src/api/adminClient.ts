/**
 * Isolated Admin Control-Plane HTTP Client (`/api/*`).
 * Only this client handles Admin session cookies and triggers `onAdminUnauthorized` on 401.
 * Playground `/v1/*` requests MUST use `gatewayClient.ts`.
 */
import type {
  AdminMeDTO, AdminSettingsDTO, AdminSettingsPatchRequest, ApiKeyCreateRequest,
  ApiKeyCreateResponseDTO, ApiKeyDeleteResponseDTO, ApiKeyDTO, ApiKeyPruneResponseDTO,
  ApiKeyUpdateRequest, CatalogImportResponseDTO, CatalogResponseDTO,
  ChangePasswordRequest, EmergencyStopResultDTO, GDriveOAuthStartRequest,
  GDriveOAuthStartResponseDTO, GpuRateKey, HfModelSearchResponseDTO,
  JobDTO, JobKind, LoginRequest, ModelComfyConfigRequest, ModelSpecDTO,
  NotebookCellExecutionDTO, NotebookCellRunRequest, NotebookCreateRequest,
  NotebookImportIpynbRequest, NotebookRunSelectedRequest, NotebookUpdateRequest, NsfwVisibility,
  OrphanAdoptRequest, OrphanScanResultDTO, OrphanSessionDTO, QuotaUsageDTO, RuntimeComfyModelsDTO,
  RuntimeDriveMountRequest, RuntimeDriveSyncRequest, RuntimeDriveSyncResponseDTO,
  RuntimeDTO, RuntimeLaunchRequest, RuntimeModelDownloadRequest,
  RuntimeModelDownloadResponseDTO, RuntimeModelStageRequest, RuntimeModelStageResponseDTO,
  RuntimeNotebookDTO, RuntimeNotebookStateDTO,
  RuntimeNotebookUpdateRequest, RuntimeOutputsResponseDTO, RuntimePruneResponseDTO,
  RuntimeSecretsStatusDTO, RuntimeSecretsUpdateRequest, StudioAssetBatchDeleteResponseDTO,
  StudioAssetBatchUpdateResponseDTO, StudioAssetDTO, StudioAssetListResponseDTO,
  StudioAssetNsfwScanResponseDTO, StudioAssetPatchRequest, SyncOutputsNowResponseDTO,
  TrackerFeedResponseDTO, TrackerItemActionResponseDTO, TrackerSyncConfigDTO,
  TrackerSyncConfigUpdateRequest, TrackerSyncResultDTO,
  UserCreateRequest, UserDTO, UserUpdateRequest,
  VoiceCatalogResponseDTO, VoiceCreateRequest, VoiceDesignPreviewRequest,
  VoiceDesignPreviewResponseDTO, VoiceExtractCommitRequest, VoiceExtractCommitResponseDTO,
  VoiceExtractJobDTO, VoiceExtractRematchRequest, VoiceExtractSeparationMode,
  VoiceFinetuneCreateRequest, VoiceFinetuneJobDTO,
  VoicePreviewRequest, VoicePreviewResponseDTO, VoiceProfileDTO, VoiceType, VoiceUpdateRequest,
  WorkflowAnalyzeResponseDTO, WorkflowCategory,
  WorkflowCreateRequest, WorkflowDTO, WorkflowLaunchPlanDTO, WorkflowPushToComfyRequest,
  WorkflowPushToComfyResponseDTO, WorkflowRunDTO, WorkflowRunRequest, WorkflowUpdateRequest,
} from '../types/api';

export class AdminApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly retryAfterSec: number | null;
  readonly details: unknown;

  constructor(
    message: string,
    status: number,
    code = 'api_error',
    retryAfterSec: number | null = null,
    details: unknown = null,
  ) {
    super(message);
    this.name = 'AdminApiError';
    this.status = status;
    this.code = code;
    this.retryAfterSec = retryAfterSec;
    this.details = details;
  }
}

type UnauthorizedListener = () => void;
const unauthorizedListeners = new Set<UnauthorizedListener>();

export function subscribeAdminUnauthorized(listener: UnauthorizedListener): () => void {
  unauthorizedListeners.add(listener);
  return () => { unauthorizedListeners.delete(listener); };
}

export function notifyAdminUnauthorized(): void {
  for (const listener of unauthorizedListeners) listener();
}

async function parseErrorBody(res: Response): Promise<{ message: string; code: string; details: unknown }> {
  const text = await res.text();
  if (!text) return { message: `请求失败 (HTTP ${res.status})`, code: `http_${res.status}`, details: null };
  try {
    const json = JSON.parse(text) as Record<string, unknown>;
    const errObj = json.error as Record<string, unknown> | string | undefined;
    if (errObj && typeof errObj === 'object') {
      return {
        message: String(errObj.message ?? json.detail ?? `请求失败 (HTTP ${res.status})`),
        code: String(errObj.code ?? `http_${res.status}`),
        details: errObj,
      };
    }
    if (typeof json.detail === 'string') {
      return { message: json.detail, code: String(json.code ?? `http_${res.status}`), details: json };
    }
    if (Array.isArray(json.detail) && json.detail.length > 0) {
      const first = json.detail[0] as Record<string, unknown>;
      return { message: String(first.msg ?? `参数校验失败 (HTTP ${res.status})`), code: 'validation_error', details: json.detail };
    }
    if (typeof json.message === 'string') {
      return { message: json.message, code: String(json.code ?? `http_${res.status}`), details: json };
    }
    return { message: text.slice(0, 300), code: `http_${res.status}`, details: json };
  } catch {
    return { message: text.slice(0, 300), code: `http_${res.status}`, details: null };
  }
}

async function adminRequest<T>(
  path: string,
  options: RequestInit & { suppressAuthRedirect?: boolean } = {},
): Promise<T> {
  const { suppressAuthRedirect = false, headers: customHeaders, ...rest } = options;
  const headers = new Headers(customHeaders);
  if (rest.body !== undefined && !(rest.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  if (!headers.has('Accept')) headers.set('Accept', 'application/json');

  const res = await fetch(path, { ...rest, headers, credentials: 'include' });
  if (!res.ok) {
    const parsed = await parseErrorBody(res);
    const retryHeader = res.headers.get('Retry-After');
    const retryAfterSec = retryHeader && /^\d+$/.test(retryHeader) ? Number(retryHeader) : null;
    if (res.status === 401 && !suppressAuthRedirect) {
      notifyAdminUnauthorized();
    }
    throw new AdminApiError(parsed.message, res.status, parsed.code, retryAfterSec, parsed.details);
  }
  if (res.status === 204 || !(res.headers.get('Content-Type') ?? '').includes('application/json')) {
    return undefined as T;
  }
  return (await res.json()) as T;
}

const enc = encodeURIComponent;
const jsonReq = <T>(path: string, method: string, body?: unknown, suppressAuthRedirect = false) =>
  adminRequest<T>(path, {
    method,
    body: body === undefined ? undefined : JSON.stringify(body),
    suppressAuthRedirect,
  });

function unwrapList<T>(data: unknown, keys: string[]): T[] {
  if (Array.isArray(data)) return data as T[];
  if (data && typeof data === 'object') {
    const obj = data as Record<string, unknown>;
    for (const k of keys) if (Array.isArray(obj[k])) return obj[k] as T[];
  }
  return [];
}

function qs(entries: Record<string, string | number | boolean | undefined>): string {
  const params = new URLSearchParams();
  for (const [k, v] of Object.entries(entries)) {
    if (v !== undefined && String(v).trim() !== '') params.set(k, String(v).trim());
  }
  const s = params.toString();
  return s ? `?${s}` : '';
}

export const adminClient = {
  // Auth
  me: () => adminRequest<AdminMeDTO>('/api/auth/me', { suppressAuthRedirect: true }),
  login: (body: LoginRequest) => jsonReq<AdminMeDTO>('/api/auth/login', 'POST', body, true),
  logout: () => jsonReq<void>('/api/auth/logout', 'POST', undefined, true),
  changePassword: (body: ChangePasswordRequest) => jsonReq<{ ok: boolean }>('/api/auth/change-password', 'POST', body),

  // Users
  listUsers: async () => unwrapList<UserDTO>(await adminRequest<unknown>('/api/admin/users'), ['users', 'items']),
  createUser: (body: UserCreateRequest) => jsonReq<UserDTO>('/api/admin/users', 'POST', body),
  updateUser: (userId: string, body: UserUpdateRequest) => jsonReq<UserDTO>(`/api/admin/users/${enc(userId)}`, 'PATCH', body),
  deleteUser: (userId: string) => jsonReq<void>(`/api/admin/users/${enc(userId)}`, 'DELETE'),

  // Settings & Runtime Secret Vault
  updateSettings: (patch: AdminSettingsPatchRequest) => jsonReq<AdminSettingsDTO>('/api/admin/settings', 'PATCH', patch),
  getRuntimeSecrets: () => adminRequest<RuntimeSecretsStatusDTO>('/api/admin/keys/secrets'),
  updateRuntimeSecrets: (payload: RuntimeSecretsUpdateRequest) =>
    jsonReq<RuntimeSecretsStatusDTO>('/api/admin/keys/secrets', 'PUT', payload),
  startGDriveOAuth: (payload: GDriveOAuthStartRequest) =>
    jsonReq<GDriveOAuthStartResponseDTO>('/api/admin/keys/gdrive-oauth/start', 'POST', payload),

  // Catalog
  getCatalog: () => adminRequest<CatalogResponseDTO>('/api/admin/catalog'),
  updateGpuRates: (rates: Partial<Record<GpuRateKey, number | null>>) =>
    jsonReq<CatalogResponseDTO>('/api/admin/catalog/gpu-rates', 'PUT', { rates }),
  importCatalogModels: (models: ModelSpecDTO[]) =>
    jsonReq<CatalogImportResponseDTO>('/api/admin/catalog/import', 'POST', { models }),
  deleteCustomModel: (modelId: string) =>
    jsonReq<CatalogResponseDTO>(`/api/admin/catalog/models/${enc(modelId)}`, 'DELETE'),
  updateModelComfyConfig: (modelId: string, payload: ModelComfyConfigRequest) =>
    jsonReq<CatalogResponseDTO>(`/api/admin/catalog/models/${enc(modelId)}/comfy-config`, 'PUT', payload),
  searchHfModels: (query: string, opts: { kind?: JobKind; limit?: number; signal?: AbortSignal } = {}) =>
    adminRequest<HfModelSearchResponseDTO>(
      `/api/admin/catalog/hf-search${qs({ q: query, kind: opts.kind, limit: opts.limit })}`,
      { signal: opts.signal },
    ),
  getTrackerFeed: (limit = 120) =>
    adminRequest<TrackerFeedResponseDTO>(`/api/admin/catalog/tracker-feed${qs({ limit })}`),
  updateTrackerConfig: (patch: TrackerSyncConfigUpdateRequest) =>
    jsonReq<TrackerSyncConfigDTO>('/api/admin/catalog/tracker-config', 'PUT', patch),
  triggerTrackerSync: (force = false) =>
    jsonReq<TrackerSyncResultDTO>(`/api/admin/catalog/tracker-sync${qs({ force: force ? 'true' : undefined })}`, 'POST'),
  importTrackerItem: (modelId: string) =>
    jsonReq<TrackerItemActionResponseDTO>(`/api/admin/catalog/tracker-feed/${enc(modelId)}/import`, 'POST'),
  dismissTrackerItem: (modelId: string, restore = false) =>
    jsonReq<TrackerItemActionResponseDTO>(
      `/api/admin/catalog/tracker-feed/${enc(modelId)}/dismiss${qs({ restore: restore ? 'true' : undefined })}`,
      'POST',
    ),

  // Quota, Orphans & Emergency Stop
  getQuota: () => adminRequest<QuotaUsageDTO>('/api/admin/quota'),
  refreshQuota: () => jsonReq<QuotaUsageDTO>('/api/admin/quota/refresh', 'POST'),
  listOrphans: async () => unwrapList<OrphanSessionDTO>(await adminRequest<unknown>('/api/admin/orphans'), ['orphans', 'items']),
  async scanAndReapOrphans(reap = true): Promise<OrphanScanResultDTO> {
    const data = await jsonReq<unknown>(reap ? '/api/admin/orphans/reap' : '/api/admin/orphans/scan', 'POST');
    if (Array.isArray(data)) return { orphans: data as OrphanSessionDTO[], orphan_count: data.length };
    const obj = (data ?? {}) as Record<string, unknown>;
    const orphans = unwrapList<OrphanSessionDTO>(obj, ['orphans', 'items']);
    return {
      orphans,
      reaped_count: typeof obj.reaped_count === 'number' ? obj.reaped_count : undefined,
      orphan_count: typeof obj.orphan_count === 'number' ? obj.orphan_count : orphans.length,
      message: typeof obj.message === 'string' ? obj.message : undefined,
    };
  },
  adoptOrphan: (endpointId: string, payload: OrphanAdoptRequest) =>
    jsonReq<RuntimeDTO>(`/api/admin/orphans/${enc(endpointId)}/adopt`, 'POST', payload),
  emergencyStop: () => jsonReq<EmergencyStopResultDTO>('/api/admin/emergency-stop', 'POST'),

  // Runtimes
  listRuntimes: async () => unwrapList<RuntimeDTO>(await adminRequest<unknown>('/api/admin/runtimes'), ['runtimes', 'items']),
  launchRuntime: (payload: RuntimeLaunchRequest) => jsonReq<RuntimeDTO>('/api/admin/runtimes', 'POST', payload),
  stopRuntime: (runtimeId: string) => jsonReq<RuntimeDTO | void>(`/api/admin/runtimes/${enc(runtimeId)}/stop`, 'POST'),
  deleteRuntimeRecord: (runtimeId: string) =>
    jsonReq<{ deleted: boolean; runtime_id: string }>(`/api/admin/runtimes/${enc(runtimeId)}/record`, 'DELETE'),
  pruneInactiveRuntimes: () => jsonReq<RuntimePruneResponseDTO>('/api/admin/runtimes/prune', 'POST'),
  getRuntimeComfyModels: (runtimeId: string) =>
    adminRequest<RuntimeComfyModelsDTO>(`/api/admin/runtimes/${enc(runtimeId)}/comfy-models`),
  analyzeRuntimeWorkflow: (runtimeId: string, workflowJson: Record<string, unknown>) =>
    jsonReq<WorkflowAnalyzeResponseDTO>(`/api/admin/runtimes/${enc(runtimeId)}/comfy-models/analyze-workflow`, 'POST', {
      workflow_json: workflowJson,
    }),
  downloadRuntimeModels: (runtimeId: string, payload: RuntimeModelDownloadRequest) =>
    jsonReq<RuntimeModelDownloadResponseDTO>(`/api/admin/runtimes/${enc(runtimeId)}/comfy-models/download`, 'POST', payload),
  stageRuntimeModelsLocal: (runtimeId: string, payload: RuntimeModelStageRequest) =>
    jsonReq<RuntimeModelStageResponseDTO>(`/api/admin/runtimes/${enc(runtimeId)}/comfy-models/stage-local`, 'POST', payload),

  // API Keys & Jobs
  listKeys: async () => unwrapList<ApiKeyDTO>(await adminRequest<unknown>('/api/admin/keys'), ['keys', 'items']),
  createKey: (payload: ApiKeyCreateRequest) => jsonReq<ApiKeyCreateResponseDTO>('/api/admin/keys', 'POST', payload),
  updateKey: (keyId: string, payload: ApiKeyUpdateRequest) => jsonReq<ApiKeyDTO>(`/api/admin/keys/${enc(keyId)}`, 'PATCH', payload),
  revokeKey: (keyId: string) => jsonReq<ApiKeyDTO>(`/api/admin/keys/${enc(keyId)}`, 'DELETE'),
  deleteKeyRecord: (keyId: string) => jsonReq<ApiKeyDeleteResponseDTO>(`/api/admin/keys/${enc(keyId)}/record`, 'DELETE'),
  pruneInactiveKeys: () => jsonReq<ApiKeyPruneResponseDTO>('/api/admin/keys/prune', 'POST'),
  listJobs: async () => unwrapList<JobDTO>(await adminRequest<unknown>('/api/admin/jobs'), ['jobs', 'items']),
  cancelJob: (jobId: string) => jsonReq<JobDTO | void>(`/api/admin/jobs/${enc(jobId)}/cancel`, 'POST'),

  // Workflows
  async listWorkflows(opts: { category?: WorkflowCategory; search?: string; includeHidden?: boolean } = {}): Promise<WorkflowDTO[]> {
    const query = qs({
      category: opts.category,
      search: opts.search,
      include_hidden: opts.includeHidden ? 'true' : undefined,
    });
    return unwrapList<WorkflowDTO>(await adminRequest<unknown>(`/api/admin/workflows${query}`), ['items', 'workflows']);
  },
  getWorkflow: (id: string) => adminRequest<WorkflowDTO>(`/api/admin/workflows/${enc(id)}`),
  createWorkflow: (payload: WorkflowCreateRequest) => jsonReq<WorkflowDTO>('/api/admin/workflows', 'POST', payload),
  updateWorkflow: (id: string, payload: WorkflowUpdateRequest) => jsonReq<WorkflowDTO>(`/api/admin/workflows/${enc(id)}`, 'PUT', payload),
  deleteWorkflow: (id: string) => jsonReq<void>(`/api/admin/workflows/${enc(id)}`, 'DELETE'),
  publishWorkflow: (id: string, isPublished: boolean) =>
    jsonReq<WorkflowDTO>(`/api/admin/workflows/${enc(id)}/publish`, 'POST', { is_published: isPublished }),
  setWorkflowVisibility: (id: string, isHidden: boolean) =>
    jsonReq<WorkflowDTO>(`/api/admin/workflows/${enc(id)}/visibility`, 'POST', { is_hidden: isHidden }),
  getWorkflowLaunchPlan: (id: string) => jsonReq<WorkflowLaunchPlanDTO>(`/api/admin/workflows/${enc(id)}/launch-plan`, 'POST'),
  pushWorkflowToComfy: (id: string, payload: WorkflowPushToComfyRequest) =>
    jsonReq<WorkflowPushToComfyResponseDTO>(`/api/admin/workflows/${enc(id)}/push-to-comfyui`, 'POST', payload),
  runWorkflow: (id: string, payload: WorkflowRunRequest = {}) =>
    jsonReq<WorkflowRunDTO>(`/api/admin/workflows/${enc(id)}/run`, 'POST', payload),
  async listWorkflowRuns(opts: { workflowId?: string; status?: string; limit?: number } = {}): Promise<WorkflowRunDTO[]> {
    const query = qs({ workflow_id: opts.workflowId, status: opts.status, limit: opts.limit });
    return unwrapList<WorkflowRunDTO>(await adminRequest<unknown>(`/api/admin/workflows/runs${query}`), ['items', 'runs']);
  },
  getWorkflowRun: (runId: string) => adminRequest<WorkflowRunDTO>(`/api/admin/workflows/runs/${enc(runId)}`),
  cancelWorkflowRun: (runId: string) => jsonReq<WorkflowRunDTO>(`/api/admin/workflows/runs/${enc(runId)}/cancel`, 'POST'),

  // Studio Assets
  listAssets: (opts: {
    kind?: string; source?: string; category?: string; nsfw?: NsfwVisibility;
    pinned?: boolean; tag?: string; q?: string;
    workflowRunId?: string; limit?: number; offset?: number;
    signal?: AbortSignal;
  } = {}) =>
    adminRequest<StudioAssetListResponseDTO>(
      `/api/admin/assets${qs({
        kind: opts.kind,
        source: opts.source,
        category: opts.category,
        nsfw: opts.nsfw,
        pinned: opts.pinned === undefined ? undefined : String(opts.pinned),
        tag: opts.tag,
        q: opts.q,
        workflow_run_id: opts.workflowRunId,
        limit: opts.limit,
        offset: opts.offset,
      })}`,
      opts.signal ? { signal: opts.signal } : undefined,
    ),
  uploadAsset(
    file: File,
    opts: { title?: string; tags?: string[]; pinned?: boolean; category?: string; isNsfw?: boolean } = {},
  ): Promise<StudioAssetDTO> {
    const form = new FormData();
    form.append('file', file);
    if (opts.title?.trim()) form.append('title', opts.title.trim());
    if (opts.tags?.length) form.append('tags', opts.tags.join(','));
    if (opts.pinned) form.append('pinned', 'true');
    if (opts.category?.trim()) form.append('category', opts.category.trim());
    if (opts.isNsfw !== undefined) form.append('is_nsfw', opts.isNsfw ? 'true' : 'false');
    return adminRequest<StudioAssetDTO>('/api/admin/assets/upload', { method: 'POST', body: form });
  },
  promoteArtifactToAsset: (
    artifactId: string,
    opts: { title?: string; pinned?: boolean; tags?: string; category?: string; isNsfw?: boolean } = {},
  ) =>
    jsonReq<StudioAssetDTO>(
      `/api/admin/assets/from-artifact/${enc(artifactId)}${qs({
        title: opts.title,
        tags: opts.tags,
        pinned: opts.pinned ? 'true' : undefined,
        category: opts.category,
        is_nsfw: opts.isNsfw === undefined ? undefined : String(opts.isNsfw),
      })}`,
      'POST',
    ),
  patchAsset: (assetId: string, payload: StudioAssetPatchRequest) =>
    jsonReq<StudioAssetDTO>(`/api/admin/assets/${enc(assetId)}`, 'PATCH', payload),
  batchUpdateAssets: (assetIds: string[], opts: { category?: string | null; is_nsfw?: boolean | null }) =>
    jsonReq<StudioAssetBatchUpdateResponseDTO>('/api/admin/assets/batch-update', 'POST', {
      asset_ids: assetIds,
      category: opts.category ?? undefined,
      is_nsfw: opts.is_nsfw ?? undefined,
    }),
  scanAssetsNsfw: (opts: { dry_run?: boolean; include_already_marked?: boolean } = {}) =>
    jsonReq<StudioAssetNsfwScanResponseDTO>('/api/admin/assets/scan-nsfw', 'POST', {
      dry_run: Boolean(opts.dry_run),
      include_already_marked: Boolean(opts.include_already_marked),
    }),
  deleteAsset: (assetId: string, opts: { force?: boolean } = {}) =>
    jsonReq<void>(`/api/admin/assets/${enc(assetId)}${opts.force ? '?force=true' : ''}`, 'DELETE'),
  batchDeleteAssets: (assetIds: string[], opts: { force?: boolean } = {}) =>
    jsonReq<StudioAssetBatchDeleteResponseDTO>('/api/admin/assets/batch-delete', 'POST', {
      asset_ids: assetIds,
      force: Boolean(opts.force),
    }),

  // Runtime Notebooks, GDrive Persistence & Real-Time Output Sync
  listNotebooks: async () =>
    unwrapList<RuntimeNotebookDTO>(await adminRequest<unknown>('/api/admin/notebooks'), ['items', 'notebooks']),
  getNotebook: (id: string) => adminRequest<RuntimeNotebookDTO>(`/api/admin/notebooks/${enc(id)}`),
  createNotebook: (payload: NotebookCreateRequest) => jsonReq<RuntimeNotebookDTO>('/api/admin/notebooks', 'POST', payload),
  updateNotebook: (id: string, payload: NotebookUpdateRequest) =>
    jsonReq<RuntimeNotebookDTO>(`/api/admin/notebooks/${enc(id)}`, 'PATCH', payload),
  deleteNotebook: (id: string) =>
    jsonReq<{ deleted: boolean; notebook_id: string }>(`/api/admin/notebooks/${enc(id)}`, 'DELETE'),
  importNotebookIpynb: (payload: NotebookImportIpynbRequest) =>
    jsonReq<RuntimeNotebookDTO>('/api/admin/notebooks/import-ipynb', 'POST', payload),
  exportNotebookIpynbUrl: (id: string) => `/api/admin/notebooks/${enc(id)}/export-ipynb`,
  getRuntimeNotebook: (runtimeId: string) =>
    adminRequest<RuntimeNotebookStateDTO>(`/api/admin/runtimes/${enc(runtimeId)}/notebook`),
  updateRuntimeNotebook: (runtimeId: string, payload: RuntimeNotebookUpdateRequest) =>
    jsonReq<RuntimeNotebookStateDTO>(`/api/admin/runtimes/${enc(runtimeId)}/notebook`, 'PUT', payload),
  runRuntimeCell: (runtimeId: string, cellId: string, payload: NotebookCellRunRequest = {}) =>
    jsonReq<NotebookCellExecutionDTO>(`/api/admin/runtimes/${enc(runtimeId)}/notebook/cells/${enc(cellId)}/run`, 'POST', payload),
  runRuntimeSelectedCells: (runtimeId: string, payload: NotebookRunSelectedRequest = {}) =>
    jsonReq<NotebookCellExecutionDTO[]>(`/api/admin/runtimes/${enc(runtimeId)}/notebook/run-selected`, 'POST', payload),
  mountRuntimeDrive: (runtimeId: string, payload: RuntimeDriveMountRequest = {}) =>
    jsonReq<RuntimeDTO>(`/api/admin/runtimes/${enc(runtimeId)}/drive/mount`, 'POST', payload),
  confirmRuntimeDriveAuth: (runtimeId: string) =>
    jsonReq<RuntimeDTO>(`/api/admin/runtimes/${enc(runtimeId)}/drive/confirm-auth`, 'POST'),
  syncRuntimeDriveNow: (runtimeId: string, payload: RuntimeDriveSyncRequest = {}) =>
    jsonReq<RuntimeDriveSyncResponseDTO>(`/api/admin/runtimes/${enc(runtimeId)}/drive/sync-now`, 'POST', payload),
  listRuntimeOutputs: (runtimeId: string) =>
    adminRequest<RuntimeOutputsResponseDTO>(`/api/admin/runtimes/${enc(runtimeId)}/outputs`),
  syncRuntimeOutputsNow: (runtimeId: string) =>
    jsonReq<SyncOutputsNowResponseDTO>(`/api/admin/runtimes/${enc(runtimeId)}/outputs/sync-now`, 'POST'),

  // Multilingual Voice Bank, Voice Design & LoRA Fine-Tuning
  listVoices: (opts: { model_id?: string; language?: string; voice_type?: VoiceType; q?: string } = {}) =>
    adminRequest<VoiceCatalogResponseDTO>(
      `/api/admin/voices${qs({
        model_id: opts.model_id,
        language: opts.language,
        voice_type: opts.voice_type,
        q: opts.q,
      })}`,
    ),
  getVoice: (voiceId: string) => adminRequest<VoiceProfileDTO>(`/api/admin/voices/${enc(voiceId)}`),
  createVoice: (payload: VoiceCreateRequest) => jsonReq<VoiceProfileDTO>('/api/admin/voices', 'POST', payload),
  updateVoice: (voiceId: string, payload: VoiceUpdateRequest) =>
    jsonReq<VoiceProfileDTO>(`/api/admin/voices/${enc(voiceId)}`, 'PATCH', payload),
  deleteVoice: (voiceId: string) => jsonReq<void>(`/api/admin/voices/${enc(voiceId)}`, 'DELETE'),
  designVoicePreview: (payload: VoiceDesignPreviewRequest) =>
    jsonReq<VoiceDesignPreviewResponseDTO>('/api/admin/voices/design-preview', 'POST', payload),
  previewVoice: (voiceId: string, payload: VoicePreviewRequest) =>
    jsonReq<VoicePreviewResponseDTO>(`/api/admin/voices/${enc(voiceId)}/preview`, 'POST', payload),
  startVoiceFinetune: (voiceId: string, payload: VoiceFinetuneCreateRequest) =>
    jsonReq<VoiceFinetuneJobDTO>(`/api/admin/voices/${enc(voiceId)}/finetune`, 'POST', payload),
  listVoiceFinetuneJobs: (opts: { voiceId?: string; limit?: number } = {}) =>
    adminRequest<VoiceFinetuneJobDTO[]>(
      `/api/admin/voices/finetune-jobs${qs({ voice_id: opts.voiceId, limit: opts.limit })}`,
    ),
  cancelVoiceFinetuneJob: (jobId: string) =>
    jsonReq<VoiceFinetuneJobDTO>(`/api/admin/voices/finetune-jobs/${enc(jobId)}/cancel`, 'POST'),

  // Multi-Speaker / Movie Voice Extraction & Diarization
  listVoiceExtractJobs: (opts: { limit?: number } = {}) =>
    adminRequest<VoiceExtractJobDTO[]>(`/api/admin/voices/extract-jobs${qs({ limit: opts.limit })}`),
  getVoiceExtractJob: (jobId: string) =>
    adminRequest<VoiceExtractJobDTO>(`/api/admin/voices/extract-jobs/${enc(jobId)}`),
  createVoiceExtractJob: (opts: {
    title?: string;
    separation_mode?: VoiceExtractSeparationMode;
    dereverb?: boolean;
    language?: string;
    num_speakers?: number;
    start_sec?: number | null;
    end_sec?: number | null;
    runtime_id?: string | null;
    source_asset_id?: string | null;
    gdrive_relpath?: string | null;
    anchor_voice_id?: string | null;
    media_file?: File | Blob | null;
    media_filename?: string;
    anchor_audio?: File | Blob | null;
    anchor_filename?: string;
  }) => {
    const fd = new FormData();
    if (opts.title?.trim()) fd.append('title', opts.title.trim());
    fd.append('separation_mode', opts.separation_mode ?? 'studio');
    fd.append('dereverb', opts.dereverb === false ? 'false' : 'true');
    fd.append('language', opts.language ?? 'auto');
    fd.append('num_speakers', String(opts.num_speakers ?? 0));
    if (opts.start_sec != null && Number.isFinite(opts.start_sec)) {
      fd.append('start_sec', String(opts.start_sec));
    }
    if (opts.end_sec != null && Number.isFinite(opts.end_sec)) {
      fd.append('end_sec', String(opts.end_sec));
    }
    if (opts.runtime_id?.trim()) fd.append('runtime_id', opts.runtime_id.trim());
    if (opts.source_asset_id?.trim()) fd.append('source_asset_id', opts.source_asset_id.trim());
    if (opts.gdrive_relpath?.trim()) fd.append('gdrive_relpath', opts.gdrive_relpath.trim());
    if (opts.anchor_voice_id?.trim()) fd.append('anchor_voice_id', opts.anchor_voice_id.trim());
    if (opts.media_file) {
      const fn = opts.media_filename
        || (opts.media_file instanceof File ? opts.media_file.name : 'source.wav');
      fd.append('media_file', opts.media_file, fn);
    }
    if (opts.anchor_audio) {
      const afn = opts.anchor_filename
        || (opts.anchor_audio instanceof File ? opts.anchor_audio.name : 'anchor.wav');
      fd.append('anchor_audio', opts.anchor_audio, afn);
    }
    return adminRequest<VoiceExtractJobDTO>('/api/admin/voices/extract-jobs', {
      method: 'POST',
      body: fd,
    });
  },
  cancelVoiceExtractJob: (jobId: string) =>
    jsonReq<VoiceExtractJobDTO>(`/api/admin/voices/extract-jobs/${enc(jobId)}/cancel`, 'POST'),
  deleteVoiceExtractJob: (jobId: string) =>
    jsonReq<void>(`/api/admin/voices/extract-jobs/${enc(jobId)}`, 'DELETE'),
  rematchVoiceExtractJob: (jobId: string, payload: VoiceExtractRematchRequest) =>
    jsonReq<VoiceExtractJobDTO>(
      `/api/admin/voices/extract-jobs/${enc(jobId)}/rematch`, 'POST', payload,
    ),
  commitVoiceExtractJob: (jobId: string, payload: VoiceExtractCommitRequest) =>
    jsonReq<VoiceExtractCommitResponseDTO>(
      `/api/admin/voices/extract-jobs/${enc(jobId)}/commit`, 'POST', payload,
    ),
};
