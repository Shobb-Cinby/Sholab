import { useCallback, useEffect, useId, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from 'react';
import { AlertCircle, Check, ChevronDown, ChevronUp, Copy, Cpu, KeyRound, Layers, Plus, RefreshCw, RotateCcw, Settings, ShieldAlert, ShieldCheck, SlidersHorizontal, Trash2, Workflow } from 'lucide-react';
import { adminClient, AdminApiError } from '../api/adminClient';
import {
  ApiKeyScopeEditor, formatScopeOneLiner, GLOBAL_API_KEY_SCOPE, isScopedValue,
  scopeFromApiKey, summarizeApiKeyScope, type ApiKeyScopeValue,
} from './ApiKeyScopeEditor';
import { ComfyConfigDialog } from './ComfyConfigDialog';
import { ConfirmDialog } from './ConfirmDialog';
import { HfModelSearchCombobox } from './HfModelSearchCombobox';
import { LlmApiConnectPanel } from './LlmApiConnectPanel';
import { TrackerSyncSection } from './TrackerSyncSection';
import { ModalSheet } from './ui/ModalSheet';
import type {
  AdminSettingsDTO, ApiKeyCreateResponseDTO, ApiKeyDTO, ApiKeyStatus, ApiKeyUpdateRequest, CatalogResponseDTO,
  GDriveSyncDir, GpuRateKey, GpuRateSource, GpuType, ModelSpecDTO, NotebookCellDTO,
  OrphanSessionDTO, ProvisionRetryMode, QuotaUsageDTO, RuntimeDTO, RuntimeNotebookDTO,
  RuntimeSecretsStatusDTO, WorkflowDTO,
} from '../types/api';
import { GDrivePersistenceFields } from './GDrivePersistenceFields';
import { safeHttpUrl } from '../utils/safeUrl';

const SAMPLE_CATALOG_MODEL_JSON = `[{"id":"qwen3-14b-instruct-gguf","display_name":"Qwen3 14B Instruct (GGUF)","kind":"chat","engine":"llm","precision":"Q4_K_M GGUF","vram_gb":11.5,"cold_start_eta_sec":70,"compatible_gpus":["T4","L4","A100","G4","H100"],"license_name":"Apache 2.0","license_tier":"permissive","license_warning":null,"description":"Custom GGUF chat model with tool-calling support.","default_params":{"temperature":0.7,"max_tokens":1024},"hf_repo":"Qwen/Qwen3-14B-GGUF","tags":["qwen3","gguf","llm"]}]`;

function extractModelsFromJsonInput(raw: string): ModelSpecDTO[] {
  const m = /```(?:json)?\s*([\s\S]*?)```/i.exec(raw.trim());
  const parsed: unknown = JSON.parse(m ? m[1].trim() : raw.trim());
  if (Array.isArray(parsed)) return parsed as ModelSpecDTO[];
  if (parsed && typeof parsed === 'object' && Array.isArray((parsed as { models?: unknown }).models)) return (parsed as { models: ModelSpecDTO[] }).models;
  throw new Error('JSON 必须是模型数组 [...] 或包含 models 数组字段的对象。');
}

export interface KeysSettingsViewProps {
  settings: AdminSettingsDTO | null;
  quota: QuotaUsageDTO | null;
  catalog: CatalogResponseDTO | null;
  runtimes?: RuntimeDTO[];
  canReadFleet?: boolean;
  canManageKeys: boolean;
  canManageSettings: boolean;
  canLaunch?: boolean;
  lockedSubTab?: SettingsSubTab;
  onSettingsUpdated: (next: AdminSettingsDTO) => void;
  onCatalogUpdated: (next: CatalogResponseDTO) => void;
  onQuotaRefresh: () => void | Promise<void>;
  onOrphanAdopted?: (runtime?: RuntimeDTO) => void | Promise<void>;
}

type SettingsSubTab = 'keys' | 'catalog' | 'system';

const formatDateTime = (iso: string | null) => {
  if (!iso) return '—';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString('zh-CN', { hour12: false });
};

const KEY_TTL_OPTIONS: ReadonlyArray<{ value: string; label: string }> = [
  { value: '', label: '永不过期' },
  { value: '24', label: '24 小时' },
  { value: '168', label: '7 天' },
  { value: '720', label: '30 天' },
  { value: '2160', label: '90 天' },
];

const resolveKeyStatus = (k: ApiKeyDTO): ApiKeyStatus => (
  k.status ?? (k.is_active ? 'active' : 'revoked')
);

const KEY_STATUS_META: Record<ApiKeyStatus, { badgeClass: string; label: string }> = {
  active: { badgeClass: 'cms-badge-success', label: '生效中' },
  expired: { badgeClass: 'cms-badge-warning', label: '已过期' },
  revoked: { badgeClass: 'cms-badge-neutral', label: '已吊销' },
};

const alertStyle = (kind: 'danger' | 'success' | 'warning') => ({ backgroundColor: `var(--${kind}-bg)`, color: `var(--${kind}-text)`, border: `1px solid var(--${kind}-border)` });

function Banner({ msg, kind, className = '' }: { msg: string | null; kind: 'danger' | 'success'; className?: string }) {
  if (!msg) return null;
  return (
    <div role={kind === 'danger' ? 'alert' : 'status'} className={`flex items-center gap-2 rounded-lg px-3.5 py-2.5 text-sm ${className}`} style={alertStyle(kind)}>
      {kind === 'danger' && <AlertCircle size={16} strokeWidth={1.75} className="shrink-0" aria-hidden="true" />}<span>{msg}</span>
    </div>
  );
}

export function KeysSettingsView({ settings, quota, catalog, runtimes = [], canReadFleet = true, canManageKeys, canManageSettings, canLaunch = true, lockedSubTab, onSettingsUpdated, onCatalogUpdated, onQuotaRefresh, onOrphanAdopted }: KeysSettingsViewProps) {
  const orphanCount = quota?.orphan_count ?? 0;
  const subTabBaseId = useId();
  const subTabRefs = useRef<Partial<Record<SettingsSubTab, HTMLButtonElement | null>>>({});

  const availableTabs = useMemo(() => {
    const items: Array<{ id: SettingsSubTab; label: string; shortLabel: string }> = [];
    if (canManageKeys) items.push({ id: 'keys', label: '密钥与配额', shortLabel: '密钥' });
    if (canManageSettings) {
      items.push({ id: 'catalog', label: '模型目录与引擎配置', shortLabel: '模型目录' });
      items.push({ id: 'system', label: '并发、费率与巡检', shortLabel: '系统设置' });
    }
    return items;
  }, [canManageKeys, canManageSettings]);

  const [internalSubTab, setActiveSubTab] = useState<SettingsSubTab>(() => (lockedSubTab ?? (canManageKeys ? 'keys' : canManageSettings && orphanCount > 0 ? 'system' : 'catalog')));
  const activeSubTab = lockedSubTab ?? internalSubTab;
  useEffect(() => {
    if (lockedSubTab) return;
    if (availableTabs.length > 0 && !availableTabs.some((t) => t.id === internalSubTab)) {
      setActiveSubTab(!canManageKeys && canManageSettings && orphanCount > 0 ? 'system' : availableTabs[0].id);
    }
  }, [availableTabs, internalSubTab, lockedSubTab, canManageKeys, canManageSettings, orphanCount]);

  const handleSubTabKeyDown = (e: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    if (availableTabs.length <= 1) return;
    const nextIdx = e.key === 'ArrowRight' ? (idx + 1) % availableTabs.length : e.key === 'ArrowLeft' ? (idx - 1 + availableTabs.length) % availableTabs.length : e.key === 'Home' ? 0 : e.key === 'End' ? availableTabs.length - 1 : -1;
    if (nextIdx < 0) return;
    e.preventDefault();
    setActiveSubTab(availableTabs[nextIdx].id);
    subTabRefs.current[availableTabs[nextIdx].id]?.focus();
  };

  const [secretsStatus, setSecretsStatus] = useState<RuntimeSecretsStatusDTO | null>(null);
  const [hfTokenInput, setHfTokenInput] = useState('');
  const [civitaiTokenInput, setCivitaiTokenInput] = useState('');
  const [rcloneConfInput, setRcloneConfInput] = useState('');
  const [oauthClientId, setOauthClientId] = useState('');
  const [oauthClientSecret, setOauthClientSecret] = useState('');
  const [startingOauth, setStartingOauth] = useState(false);
  const [redirectCopied, setRedirectCopied] = useState(false);
  const [savingSecrets, setSavingSecrets] = useState(false);
  const [secretsMsg, setSecretsMsg] = useState<string | null>(null);
  const [secretsErr, setSecretsErr] = useState<string | null>(null);
  const gdriveOAuthRedirectUri = useMemo(
    () => (typeof window !== 'undefined' ? `${window.location.origin}/api/admin/keys/gdrive-oauth/callback` : '/api/admin/keys/gdrive-oauth/callback'),
    [],
  );

  const [keys, setKeys] = useState<ApiKeyDTO[]>([]);
  const [workflowsForScope, setWorkflowsForScope] = useState<WorkflowDTO[]>([]);
  const [loadingKeys, setLoadingKeys] = useState(false);
  const [keyName, setKeyName] = useState('');
  const [rpmLimit, setRpmLimit] = useState('60');
  const [keyTtlHours, setKeyTtlHours] = useState('');
  const [createScope, setCreateScope] = useState<ApiKeyScopeValue>(GLOBAL_API_KEY_SCOPE);
  const [createScopeNonce, setCreateScopeNonce] = useState(0);
  const [createScopeExpanded, setCreateScopeExpanded] = useState(false);
  const [creatingKey, setCreatingKey] = useState(false);
  const [keyError, setKeyError] = useState<string | null>(null);
  const [keyNotice, setKeyNotice] = useState<string | null>(null);
  const [createdKeyData, setCreatedKeyData] = useState<ApiKeyCreateResponseDTO | null>(null);
  const [revealSnippetKind, setRevealSnippetKind] = useState<'chat' | 'image'>('chat');
  const [copiedTarget, setCopiedTarget] = useState<'key' | 'curl' | 'python' | null>(null);
  const [editKeyTarget, setEditKeyTarget] = useState<ApiKeyDTO | null>(null);
  const [editKeyNonce, setEditKeyNonce] = useState(0);
  const [editKeyName, setEditKeyName] = useState('');
  const [editKeyRpm, setEditKeyRpm] = useState('60');
  const [editKeyTtlAction, setEditKeyTtlAction] = useState<'keep' | 'never' | '24' | '168' | '720' | '2160'>('keep');
  const [editKeyScope, setEditKeyScope] = useState<ApiKeyScopeValue>(GLOBAL_API_KEY_SCOPE);
  const [savingEditKey, setSavingEditKey] = useState(false);
  const [editKeyError, setEditKeyError] = useState<string | null>(null);
  const [revokeTarget, setRevokeTarget] = useState<ApiKeyDTO | null>(null);
  const [revoking, setRevoking] = useState(false);
  const [deleteKeyTarget, setDeleteKeyTarget] = useState<ApiKeyDTO | null>(null);
  const [deletingKey, setDeletingKey] = useState(false);
  const [pruneConfirmOpen, setPruneConfirmOpen] = useState(false);
  const [pruningKeys, setPruningKeys] = useState(false);

  const [comfyConfigModel, setComfyConfigModel] = useState<ModelSpecDTO | null>(null);
  const [catalogJson, setCatalogJson] = useState('');
  const [importingCatalog, setImportingCatalog] = useState(false);
  const [catalogImportMsg, setCatalogImportMsg] = useState<string | null>(null);
  const [catalogImportErr, setCatalogImportErr] = useState<string | null>(null);
  const [promptCopied, setPromptCopied] = useState(false);

  const [maxConcurrentGpus, setMaxConcurrentGpus] = useState(() => String(settings?.max_concurrent_gpus ?? 5));
  const [idleTimeoutSec, setIdleTimeoutSec] = useState(() => String(settings?.default_idle_timeout_sec ?? 900));
  const [hardCeilingSec, setHardCeilingSec] = useState(() => String(settings?.hard_session_ceiling_sec ?? 7200));
  const [defaultRetryMode, setDefaultRetryMode] = useState<ProvisionRetryMode>(() => settings?.default_provision_retry_mode ?? 'fixed_count');
  const [defaultMaxRetries, setDefaultMaxRetries] = useState(() => String(settings?.default_provision_max_retries ?? 10));
  const [defaultRetryIntervalSec, setDefaultRetryIntervalSec] = useState(() => String(settings?.default_provision_retry_interval_sec ?? 15));
  const [savingSettings, setSavingSettings] = useState(false);
  const [settingsStatus, setSettingsStatus] = useState<string | null>(null);
  const [settingsError, setSettingsError] = useState<string | null>(null);
  const [orphans, setOrphans] = useState<OrphanSessionDTO[]>([]);
  const [orphanBusy, setOrphanBusy] = useState(false);
  const [orphanStatus, setOrphanStatus] = useState<string | null>(null);
  const [adoptTarget, setAdoptTarget] = useState<OrphanSessionDTO | null>(null);
  const [adoptLabel, setAdoptLabel] = useState('');
  const [adoptMode, setAdoptMode] = useState<'bootstrap' | 'attach_only' | 'notebook'>('notebook');
  const [adoptModels, setAdoptModels] = useState<string[]>([]);
  const [adoptEngines, setAdoptEngines] = useState<Array<'comfyui' | 'tts' | 'llm'>>(['comfyui']);
  const [adoptWarmup, setAdoptWarmup] = useState(true);
  const [adoptNotebooks, setAdoptNotebooks] = useState<RuntimeNotebookDTO[]>([]);
  const [adoptNotebookId, setAdoptNotebookId] = useState('nb_builtin_studio_default');
  const [adoptNotebookCells, setAdoptNotebookCells] = useState<NotebookCellDTO[]>([]);
  const [adoptRunCellsOnAdopt, setAdoptRunCellsOnAdopt] = useState(false);
  const [adoptGdriveEnabled, setAdoptGdriveEnabled] = useState(false);
  const [adoptGdriveFolder, setAdoptGdriveFolder] = useState('ColabStudio');
  const [adoptGdriveSyncDirs, setAdoptGdriveSyncDirs] = useState<GDriveSyncDir[]>(['outputs', 'workspace', 'comfy_user', 'models', 'hf_cache', 'custom_nodes']);
  const [adoptSyncToVps, setAdoptSyncToVps] = useState(true);
  const [adopting, setAdopting] = useState(false);
  const [adoptError, setAdoptError] = useState<string | null>(null);

  const gpuRatesHeadingId = useId();
  const [gpuRateInputs, setGpuRateInputs] = useState<Partial<Record<GpuRateKey, string>>>({});
  const [invalidRateKey, setInvalidRateKey] = useState<GpuRateKey | null>(null);
  const [savingGpuRates, setSavingGpuRates] = useState(false);
  const [gpuRatesStatus, setGpuRatesStatus] = useState<string | null>(null);
  const [gpuRatesError, setGpuRatesError] = useState<string | null>(null);

  interface RateEntry {
    rateKey: GpuRateKey;
    displayName: string;
    vramGb: number;
    cuPerHour: number;
    defaultRate: number;
    source: GpuRateSource;
    updatedAt: string | null;
    isVariant: boolean;
  }

  const gpuRateEntries = useMemo<RateEntry[]>(() => {
    const out: RateEntry[] = [];
    for (const g of catalog?.gpus ?? []) {
      if (g.variants && g.variants.length > 0) {
        for (const v of g.variants) {
          out.push({
            rateKey: v.variant_id,
            displayName: v.display_name,
            vramGb: v.vram_gb,
            cuPerHour: v.cu_per_hour,
            defaultRate: v.default_cu_per_hour ?? v.cu_per_hour,
            source: v.cu_rate_source ?? 'reference',
            updatedAt: v.cu_rate_updated_at ?? null,
            isVariant: true,
          });
        }
      } else {
        out.push({
          rateKey: g.gpu_type,
          displayName: g.display_name,
          vramGb: g.vram_gb,
          cuPerHour: g.cu_per_hour,
          defaultRate: g.default_cu_per_hour ?? g.cu_per_hour,
          source: g.cu_rate_source ?? 'reference',
          updatedAt: g.cu_rate_updated_at ?? null,
          isVariant: false,
        });
      }
    }
    return out;
  }, [catalog?.gpus]);

  const gpuRatesSyncKey = useMemo(
    () => gpuRateEntries.map((e) => `${e.rateKey}:${e.cuPerHour}:${e.source}`).join('|'),
    [gpuRateEntries],
  );
  const gpuRateEntriesRef = useRef(gpuRateEntries);
  gpuRateEntriesRef.current = gpuRateEntries;
  useEffect(() => {
    const entries = gpuRateEntriesRef.current;
    if (!entries.length) return;
    const next: Partial<Record<GpuRateKey, string>> = {};
    for (const entry of entries) next[entry.rateKey] = entry.cuPerHour.toFixed(2);
    setGpuRateInputs(next);
  }, [gpuRatesSyncKey]);

  useEffect(() => {
    if (!settings) return;
    setMaxConcurrentGpus(String(settings.max_concurrent_gpus));
    setIdleTimeoutSec(String(settings.default_idle_timeout_sec));
    setHardCeilingSec(String(settings.hard_session_ceiling_sec));
    setDefaultRetryMode(settings.default_provision_retry_mode ?? 'fixed_count');
    setDefaultMaxRetries(String(settings.default_provision_max_retries ?? 10));
    setDefaultRetryIntervalSec(String(settings.default_provision_retry_interval_sec ?? 15));
  }, [settings]);

  const loadKeysAndSecrets = useCallback(async () => {
    setLoadingKeys(true); setKeyError(null);
    try {
      const [keyRes, secRes, wfRes] = await Promise.allSettled([
        adminClient.listKeys(),
        adminClient.getRuntimeSecrets(),
        adminClient.listWorkflows({ includeHidden: false }),
      ]);
      if (keyRes.status === 'fulfilled') setKeys(keyRes.value);
      else setKeyError(keyRes.reason instanceof AdminApiError ? keyRes.reason.message : '加载 API 密钥列表失败');
      if (secRes.status === 'fulfilled') { setSecretsStatus(secRes.value); setSecretsErr(null); }
      else setSecretsErr(secRes.reason instanceof AdminApiError ? secRes.reason.message : '加载运行时密钥保险箱状态失败');
      if (wfRes.status === 'fulfilled') setWorkflowsForScope(wfRes.value);
    } finally { setLoadingKeys(false); }
  }, []);
  useEffect(() => { if (canManageKeys) void loadKeysAndSecrets(); }, [canManageKeys, loadKeysAndSecrets]);
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const params = new URLSearchParams(window.location.search);
    const status = params.get('gdrive_oauth');
    if (!status) return;
    const reason = params.get('reason');
    params.delete('gdrive_oauth');
    params.delete('reason');
    const cleanSearch = params.toString();
    window.history.replaceState(null, '', `${window.location.pathname}${cleanSearch ? `?${cleanSearch}` : ''}${window.location.hash}`);
    if (status === 'success') {
      setSecretsErr(null);
      setSecretsMsg('✓ Google Drive API v3 OAuth 授权绑定成功！已加密写入密钥保险箱，后续新开实例与 24h 自动重拉将全程免手动授权。');
      void loadKeysAndSecrets();
    } else if (status === 'error') {
      setSecretsMsg(null);
      setSecretsErr(reason || 'Google Drive OAuth 授权未完成，请重试。');
    }
  }, [loadKeysAndSecrets]);
  const handleStartGDriveOAuth = async () => {
    const cid = oauthClientId.trim();
    const csec = oauthClientSecret.trim();
    if (!cid || !csec) {
      setSecretsErr('请先填入从 Google Cloud Console 复制的 Client ID 与 Client Secret。');
      return;
    }
    setStartingOauth(true); setSecretsErr(null); setSecretsMsg(null);
    try {
      const res = await adminClient.startGDriveOAuth({
        client_id: cid,
        client_secret: csec,
        redirect_uri: gdriveOAuthRedirectUri,
      });
      const safeAuthUrl = safeHttpUrl(res.auth_url);
      if (!safeAuthUrl) throw new Error('返回的 OAuth 授权地址协议不安全或格式无效。');
      window.location.assign(safeAuthUrl);
    } catch (e) {
      setSecretsErr(e instanceof AdminApiError ? e.message : '发起 Google OAuth 授权失败。');
      setStartingOauth(false);
    }
  };
  const handleCopyRedirectUri = async () => {
    try {
      await navigator.clipboard.writeText(gdriveOAuthRedirectUri);
      setRedirectCopied(true);
      window.setTimeout(() => setRedirectCopied(false), 1800);
    } catch { /* ignore */ }
  };
  useEffect(() => {
    if (!canManageKeys) return;
    const onSecretsUpdated = () => {
      void adminClient.getRuntimeSecrets().then((s) => { setSecretsStatus(s); setSecretsErr(null); }).catch(() => {});
    };
    window.addEventListener('cms:secrets-updated', onSecretsUpdated);
    return () => window.removeEventListener('cms:secrets-updated', onSecretsUpdated);
  }, [canManageKeys]);

  const handleSaveSecrets = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (savingSecrets) return;
    const hf = hfTokenInput.trim(), civ = civitaiTokenInput.trim(), rc = rcloneConfInput.trim();
    if (!hf && !civ && !rc) { setSecretsErr('请至少输入一个需要更新的密钥或 rclone 配置。'); return; }
    setSavingSecrets(true); setSecretsErr(null); setSecretsMsg(null);
    try {
      setSecretsStatus(await adminClient.updateRuntimeSecrets({
        ...(hf ? { hf_token: hf } : {}),
        ...(civ ? { civitai_token: civ } : {}),
        ...(rc ? { rclone_gdrive_conf: rc } : {}),
      }));
      setHfTokenInput(''); setCivitaiTokenInput(''); setRcloneConfInput('');
      setSecretsMsg('运行时密钥已安全保存，输入框已清空。');
    } catch (err) { setSecretsErr(err instanceof AdminApiError ? err.message : '保存运行时密钥失败'); }
    finally { setSavingSecrets(false); }
  };

  const handleClearSecret = async (field: 'hf_token' | 'civitai_token' | 'rclone_gdrive_conf') => {
    if (savingSecrets) return;
    setSavingSecrets(true); setSecretsErr(null); setSecretsMsg(null);
    try {
      setSecretsStatus(await adminClient.updateRuntimeSecrets({ [field]: '' }));
      if (field === 'hf_token') setHfTokenInput('');
      else if (field === 'civitai_token') setCivitaiTokenInput('');
      else setRcloneConfInput('');
      const lbl = field === 'hf_token'
        ? 'HF_TOKEN'
        : field === 'civitai_token'
          ? 'CIVITAI_TOKEN'
          : 'Google Drive rclone 常驻挂载配置（新实例将回退 Colab 手动授权）';
      setSecretsMsg(`已清除 ${lbl}。`);
    } catch (err) { setSecretsErr(err instanceof AdminApiError ? err.message : '清除密钥失败'); }
    finally { setSavingSecrets(false); }
  };

  const handleCreateKey = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (creatingKey || !keyName.trim()) return;
    setCreatingKey(true); setKeyError(null); setKeyNotice(null);
    const parsedTtl = keyTtlHours ? Number(keyTtlHours) : null;
    try {
      setCreatedKeyData(await adminClient.createKey({
        name: keyName.trim(),
        rpm_limit: Number(rpmLimit) || 60,
        expires_in_hours: parsedTtl && Number.isFinite(parsedTtl) ? parsedTtl : null,
        allowed_runtime_ids: createScope.allowed_runtime_ids,
        allowed_models: createScope.allowed_models,
        allowed_workflows: createScope.allowed_workflows,
      }));
      setCopiedTarget(null);
      setKeyName('');
      setCreateScope(GLOBAL_API_KEY_SCOPE);
      setCreateScopeNonce((n) => n + 1);
      setCreateScopeExpanded(false);
      await loadKeysAndSecrets();
    } catch (err) { setKeyError(err instanceof AdminApiError ? err.message : '创建 API 密钥失败'); }
    finally { setCreatingKey(false); }
  };

  const openEditKey = (k: ApiKeyDTO) => {
    setEditKeyTarget(k);
    setEditKeyNonce((n) => n + 1);
    setEditKeyName(k.name);
    setEditKeyRpm(String(k.rpm_limit));
    setEditKeyTtlAction('keep');
    setEditKeyScope(scopeFromApiKey(k));
    setEditKeyError(null);
  };

  const handleSaveEditKey = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!editKeyTarget || savingEditKey) return;
    const trimmedName = editKeyName.trim();
    const parsedRpm = Number(editKeyRpm);
    if (!trimmedName) {
      setEditKeyError('密钥名称不能为空。');
      return;
    }
    if (!Number.isInteger(parsedRpm) || parsedRpm < 1 || parsedRpm > 6000) {
      setEditKeyError('限流 (RPM) 必须为 1–6000 的整数。');
      return;
    }
    setSavingEditKey(true); setEditKeyError(null); setKeyError(null); setKeyNotice(null);
    try {
      const payload: ApiKeyUpdateRequest = {
        name: trimmedName,
        rpm_limit: parsedRpm,
        allowed_runtime_ids: editKeyScope.allowed_runtime_ids,
        allowed_models: editKeyScope.allowed_models,
        allowed_workflows: editKeyScope.allowed_workflows,
      };
      if (editKeyTtlAction === 'never') {
        payload.expires_in_hours = null;
      } else if (editKeyTtlAction !== 'keep') {
        payload.expires_in_hours = Number(editKeyTtlAction);
      }
      const updated = await adminClient.updateKey(editKeyTarget.id, payload);
      setKeyNotice(`已更新密钥「${updated.name}」的访问权限（${formatScopeOneLiner(updated)}），下次请求立即生效。`);
      setEditKeyTarget(null);
      await loadKeysAndSecrets();
    } catch (err) {
      setEditKeyError(err instanceof AdminApiError ? err.message : '保存密钥权限失败');
    } finally {
      setSavingEditKey(false);
    }
  };

  const handleConfirmRevoke = async () => {
    if (!revokeTarget || revoking) return;
    setRevoking(true); setKeyError(null); setKeyNotice(null);
    try {
      await adminClient.revokeKey(revokeTarget.id);
      setKeyNotice(`已吊销密钥 ${revokeTarget.name}，后续推理请求将立即被拒绝。`);
      setRevokeTarget(null);
      await loadKeysAndSecrets();
    } catch (err) { setKeyError(err instanceof AdminApiError ? err.message : '吊销 API 密钥失败'); setRevokeTarget(null); }
    finally { setRevoking(false); }
  };

  const handleConfirmDeleteKey = async () => {
    if (!deleteKeyTarget || deletingKey) return;
    setDeletingKey(true); setKeyError(null); setKeyNotice(null);
    try {
      await adminClient.deleteKeyRecord(deleteKeyTarget.id);
      setKeyNotice(`已永久移除失效密钥记录 ${deleteKeyTarget.name}。`);
      setDeleteKeyTarget(null);
      await loadKeysAndSecrets();
    } catch (err) { setKeyError(err instanceof AdminApiError ? err.message : '删除密钥记录失败'); setDeleteKeyTarget(null); }
    finally { setDeletingKey(false); }
  };

  const handleConfirmPruneKeys = async () => {
    if (pruningKeys) return;
    setPruningKeys(true); setKeyError(null); setKeyNotice(null);
    try {
      const res = await adminClient.pruneInactiveKeys();
      setKeyNotice(res.deleted_count > 0 ? `已批量清理 ${res.deleted_count} 条已吊销或已过期的密钥记录。` : '当前没有需要清理的失效密钥。');
      setPruneConfirmOpen(false);
      await loadKeysAndSecrets();
    } catch (err) { setKeyError(err instanceof AdminApiError ? err.message : '清理失效密钥失败'); setPruneConfirmOpen(false); }
    finally { setPruningKeys(false); }
  };

  const handleCopy = async (text: string, target: 'key' | 'curl' | 'python') => {
    try { await navigator.clipboard.writeText(text); setCopiedTarget(target); window.setTimeout(() => setCopiedTarget(null), 2000); } catch { /* ignore */ }
  };

  const handleImportCatalog = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (importingCatalog || !catalogJson.trim()) return;
    setImportingCatalog(true); setCatalogImportErr(null); setCatalogImportMsg(null);
    try {
      const res = await adminClient.importCatalogModels(extractModelsFromJsonInput(catalogJson));
      onCatalogUpdated(res.catalog); setCatalogJson('');
      setCatalogImportMsg(`成功导入/更新 ${res.imported_count} 个模型（总目录 ${res.catalog.models.length} 个）`);
    } catch (err) { setCatalogImportErr(err instanceof AdminApiError ? err.message : err instanceof Error ? err.message : '导入模型表单失败'); }
    finally { setImportingCatalog(false); }
  };

  const handleDeleteCustomModel = async (modelId: string) => {
    setCatalogImportErr(null);
    try { onCatalogUpdated(await adminClient.deleteCustomModel(modelId)); setCatalogImportMsg(`已移除自定义模型 ${modelId}`); }
    catch (err) { setCatalogImportErr(err instanceof AdminApiError ? err.message : '移除自定义模型失败'); }
  };

  const handleSaveSettings = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (savingSettings) return;
    setSavingSettings(true); setSettingsStatus(null); setSettingsError(null);
    try {
      onSettingsUpdated(await adminClient.updateSettings({
        max_concurrent_gpus: Number(maxConcurrentGpus),
        default_idle_timeout_sec: Number(idleTimeoutSec),
        hard_session_ceiling_sec: Number(hardCeilingSec),
        default_provision_retry_mode: defaultRetryMode,
        default_provision_max_retries: Number(defaultMaxRetries),
        default_provision_retry_interval_sec: Number(defaultRetryIntervalSec),
      }));
      setSettingsStatus('系统配置已保存并生效。');
    } catch (err) { setSettingsError(err instanceof AdminApiError ? err.message : '保存系统配置失败'); }
    finally { setSavingSettings(false); }
  };

  const handleSaveGpuRates = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (savingGpuRates || !gpuRateEntries.length) return;
    const overrides: Partial<Record<GpuRateKey, number | null>> = {};
    for (const entry of gpuRateEntries) {
      const parsed = Number((gpuRateInputs[entry.rateKey] ?? '').trim());
      if (!Number.isFinite(parsed) || parsed <= 0 || parsed > 500) {
        setInvalidRateKey(entry.rateKey);
        setGpuRatesError(`${entry.displayName} 费率必须是 0.01–500 之间的数字。`);
        document.getElementById(`gpu-rate-${entry.rateKey}`)?.focus();
        return;
      }
      const rounded = Math.round(parsed * 100) / 100;
      if (Math.abs(rounded - entry.cuPerHour) >= 0.005) {
        overrides[entry.rateKey] = rounded;
      }
    }
    if (Object.keys(overrides).length === 0) {
      setGpuRatesStatus('未检测到费率变更，无需重复保存。');
      setGpuRatesError(null);
      setInvalidRateKey(null);
      return;
    }
    setSavingGpuRates(true); setGpuRatesStatus(null); setGpuRatesError(null); setInvalidRateKey(null);
    try { onCatalogUpdated(await adminClient.updateGpuRates(overrides)); setGpuRatesStatus('GPU 费率已保存，后续估算与计费立即按新费率生效。'); }
    catch (err) { setGpuRatesError(err instanceof AdminApiError ? err.message : '保存 GPU 费率失败'); }
    finally { setSavingGpuRates(false); }
  };

  const handleResetGpuRate = async (patch: Partial<Record<GpuRateKey, number | null>>, okMsg: string) => {
    if (savingGpuRates) return;
    setSavingGpuRates(true); setGpuRatesStatus(null); setGpuRatesError(null); setInvalidRateKey(null);
    try { onCatalogUpdated(await adminClient.updateGpuRates(patch)); setGpuRatesStatus(okMsg); }
    catch (err) { setGpuRatesError(err instanceof AdminApiError ? err.message : '恢复默认费率失败'); }
    finally { setSavingGpuRates(false); }
  };

  useEffect(() => {
    if (!canManageSettings || !canReadFleet || activeSubTab !== 'system') return;
    let cancelled = false;
    void adminClient.listOrphans().then((items) => {
      if (!cancelled) setOrphans(items);
    }).catch(() => {});
    return () => { cancelled = true; };
  }, [canManageSettings, canReadFleet, activeSubTab, orphanCount]);

  const handleOrphanAction = async (reap: boolean) => {
    if (orphanBusy) return;
    setOrphanBusy(true); setOrphanStatus(null);
    try {
      const res = await adminClient.scanAndReapOrphans(reap);
      setOrphans(res.orphans);
      setOrphanStatus(reap ? `巡检完成：发现 ${res.orphans.length} 个孤立会话，已回收 ${res.reaped_count ?? 0} 个。` : `扫描完成：共发现 ${res.orphans.length} 个孤立 GPU 会话。`);
      await onQuotaRefresh();
    } catch (err) { setOrphanStatus(err instanceof AdminApiError ? err.message : '孤立会话巡检失败'); }
    finally { setOrphanBusy(false); }
  };

  const adoptNotebookIdRef = useRef(adoptNotebookId);
  adoptNotebookIdRef.current = adoptNotebookId;
  useEffect(() => {
    if (!adoptTarget) return;
    let active = true;
    void adminClient.listNotebooks().then((list) => {
      if (!active) return;
      setAdoptNotebooks(list);
      const chosen = list.find((n) => n.id === adoptNotebookIdRef.current) ?? list[0];
      if (chosen) {
        setAdoptNotebookId(chosen.id);
        setAdoptNotebookCells(chosen.cells);
      }
    }).catch(() => {});
    return () => { active = false; };
  }, [adoptTarget]);

  const openAdoptDialog = (orphan: OrphanSessionDTO) => {
    setAdoptTarget(orphan);
    setAdoptLabel(`接管 ${orphan.endpoint_id.slice(-8)}`);
    setAdoptMode('notebook');
    setAdoptModels([]);
    setAdoptEngines(['comfyui']);
    setAdoptWarmup(true);
    setAdoptRunCellsOnAdopt(false);
    setAdoptGdriveEnabled(false);
    setAdoptGdriveFolder('ColabStudio');
    setAdoptGdriveSyncDirs(['outputs', 'workspace', 'comfy_user', 'models', 'hf_cache', 'custom_nodes']);
    setAdoptSyncToVps(true);
    setAdoptError(null);
  };

  const handleConfirmAdopt = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!adoptTarget || adopting) return;
    const isAttachOnly = adoptMode === 'attach_only';
    const isNotebook = adoptMode === 'notebook';
    if (isAttachOnly && adoptEngines.length === 0) {
      setAdoptError('仅挂载模式下请至少选择一个本地监听端口对应的引擎。');
      return;
    }
    setAdopting(true);
    setAdoptError(null);
    try {
      const adopted = await adminClient.adoptOrphan(adoptTarget.endpoint_id, {
        label: adoptLabel.trim() || null,
        models: isAttachOnly || isNotebook ? [] : adoptModels,
        engines: isAttachOnly ? adoptEngines : [],
        attach_only: isAttachOnly,
        warmup_models: isAttachOnly || isNotebook ? false : adoptWarmup,
        idle_timeout_sec: settings?.default_idle_timeout_sec ?? 1800,
        launch_mode: isNotebook ? 'notebook' : 'standard',
        notebook_id: isNotebook ? adoptNotebookId : null,
        notebook_cells: isNotebook && adoptNotebookCells.length > 0 ? adoptNotebookCells : null,
        gdrive_enabled: adoptGdriveEnabled,
        gdrive_folder: adoptGdriveFolder.trim() || 'ColabStudio',
        gdrive_sync_dirs: adoptGdriveSyncDirs,
        sync_outputs_to_vps: adoptSyncToVps,
        run_cells_on_adopt: isNotebook ? adoptRunCellsOnAdopt : false,
      });
      const ep = adoptTarget.endpoint_id;
      setAdoptTarget(null);
      setOrphans((prev) => prev.filter((item) => item.endpoint_id !== ep));
      setOrphanStatus(isNotebook ? `已通过笔记本模式接管 ${ep}，正在打开在线脚本工作台。` : `已发起接管 ${ep}，正在跳转至算力总览查看初始化进度。`);
      await onQuotaRefresh();
      await onOrphanAdopted?.(adopted);
    } catch (err) {
      setAdoptError(err instanceof AdminApiError ? err.message : '接管孤立会话失败');
    } finally {
      setAdopting(false);
    }
  };

  const customModels = useMemo(() => (catalog?.models ?? []).filter((m) => m.source === 'custom'), [catalog]);
  const comfyModels = useMemo(() => (catalog?.models ?? []).filter((m) => m.engine === 'comfyui'), [catalog]);
  const activeKeyCount = useMemo(() => keys.filter((k) => resolveKeyStatus(k) === 'active').length, [keys]);
  const inactiveKeyCount = keys.length - activeKeyCount;
  const fallbackOrigin = typeof window !== 'undefined' && window.location.origin ? window.location.origin : 'http://127.0.0.1:39180';
  const publicBaseUrl = (settings?.public_base_url || fallbackOrigin).replace(/\/+$/, '');
  const plaintextKey = createdKeyData?.plaintext_key ?? '';
  const chatCurlSnippet = `curl -N -X POST "${publicBaseUrl}/v1/chat/completions" \\\n  -H "Authorization: Bearer ${plaintextKey}" \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"qwen3-8b-instruct","messages":[{"role":"user","content":"你好，请自我介绍"}],"stream":true}'`;
  const chatPythonSnippet = `from openai import OpenAI\n\nclient = OpenAI(base_url="${publicBaseUrl}/v1", api_key="${plaintextKey}")\nresp = client.chat.completions.create(\n    model="qwen3-8b-instruct",\n    messages=[{"role": "user", "content": "你好，请自我介绍"}],\n)\nprint(resp.choices[0].message.content)`;
  const imgCurlSnippet = `curl -X POST "${publicBaseUrl}/v1/images/generations" \\\n  -H "Authorization: Bearer ${plaintextKey}" \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"flux-2-klein-9b","prompt":"cinematic studio portrait","size":"1024x1024"}'`;
  const imgPythonSnippet = `from openai import OpenAI\n\nclient = OpenAI(base_url="${publicBaseUrl}/v1", api_key="${plaintextKey}")\nimg = client.images.generate(model="flux-2-klein-9b", prompt="cinematic studio portrait")\nprint(img.data[0].url)`;
  const curlSnippet = revealSnippetKind === 'chat' ? chatCurlSnippet : imgCurlSnippet;
  const pythonSnippet = revealSnippetKind === 'chat' ? chatPythonSnippet : imgPythonSnippet;

  if (availableTabs.length === 0) return <div className="cms-card p-6 text-sm" style={{ color: 'var(--text-secondary)' }}>当前账号暂无管理 API 密钥或系统配置的权限，如需调整请联系 owner 授权。</div>;

  return (
    <div className="flex min-w-0 flex-col gap-5">
      {!lockedSubTab && (
        <div className="flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between">
          <div role="tablist" aria-label="密钥与系统设置子分区" className="cms-segmented flex w-full flex-nowrap items-center gap-1 overflow-x-auto sm:inline-flex sm:w-auto">
            {availableTabs.map((tab, idx) => {
              const selected = activeSubTab === tab.id, Icon = tab.id === 'keys' ? KeyRound : tab.id === 'catalog' ? Layers : Settings;
              return (
                <button key={tab.id} ref={(el) => { subTabRefs.current[tab.id] = el; }} type="button" role="tab" id={`${subTabBaseId}-tab-${tab.id}`} aria-selected={selected} tabIndex={selected ? 0 : -1} className="cms-segmented-btn min-w-0 flex-1 shrink-0 justify-center whitespace-nowrap px-2.5 sm:flex-initial sm:px-3.5" onClick={() => setActiveSubTab(tab.id)} onKeyDown={(e) => handleSubTabKeyDown(e, idx)}>
                  <Icon size={15} strokeWidth={1.75} aria-hidden="true" /><span className="sm:hidden">{tab.shortLabel}</span><span className="hidden sm:inline">{tab.label}</span>
                  {tab.id === 'system' && orphanCount > 0 && <span className="cms-badge cms-badge-warning tabular-nums ml-0.5">{orphanCount}</span>}
                </button>
              );
            })}
          </div>
          {canManageSettings && orphanCount > 0 && activeSubTab !== 'system' && (
            <div role="status" className="flex flex-wrap items-center justify-between gap-2.5 rounded-lg px-3.5 py-2 text-xs" style={alertStyle('warning')}>
              <span className="flex items-center gap-1.5 font-medium"><ShieldAlert size={15} strokeWidth={1.75} className="shrink-0" aria-hidden="true" /><span>检测到 {orphanCount} 个孤立 GPU 会话待巡检回收</span></span>
              <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => setActiveSubTab('system')}>前往巡检回收</button>
            </div>
          )}
        </div>
      )}

      {canManageKeys && activeSubTab === 'keys' && (
        <div role="tabpanel" id={`${subTabBaseId}-panel-keys`} aria-labelledby={`${subTabBaseId}-tab-keys`} className="flex min-w-0 flex-col gap-5">
          <section className="cms-card p-4 sm:p-6" data-testid="runtime-secrets-vault">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2"><ShieldCheck size={18} strokeWidth={1.75} aria-hidden="true" /><h2 className="m-0 text-base font-semibold" style={{ color: 'var(--text-primary)' }}>运行时密钥保险箱 (HF / Civitai / Google Drive API v3 直连)</h2></div>
              <span className="tabular-nums text-xs" style={{ color: 'var(--text-muted)' }}>最近更新：{formatDateTime(secretsStatus?.updated_at ?? null)}</span>
            </div>
            <form onSubmit={(e) => void handleSaveSecrets(e)} className="flex flex-col gap-4">
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                {([
                  { field: 'hf_token', label: 'Hugging Face Token (HF_TOKEN)', configured: secretsStatus?.hf_token_configured, masked: secretsStatus?.hf_token_masked, value: hfTokenInput, setValue: setHfTokenInput, placeholder: 'hf_...' },
                  { field: 'civitai_token', label: 'Civitai API Token (CIVITAI_TOKEN)', configured: secretsStatus?.civitai_token_configured, masked: secretsStatus?.civitai_token_masked, value: civitaiTokenInput, setValue: setCivitaiTokenInput, placeholder: '输入新 Civitai Token…' },
                ] as const).map((item) => (
                  <div key={item.field} className="cms-card-inset flex min-w-0 flex-col gap-2.5 p-3.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <label htmlFor={`vault-${item.field}`} className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>{item.label}</label>
                      <span className={`cms-badge ${item.configured ? 'cms-badge-success' : 'cms-badge-neutral'}`}>{item.configured ? '已配置' : '未配置'}</span>
                    </div>
                    <div className="font-mono-data truncate text-xs" style={{ color: 'var(--text-secondary)' }}>当前掩码：{item.masked || '—'}</div>
                    <div className="flex items-center gap-2">
                      <input id={`vault-${item.field}`} name={item.field} type="password" autoComplete="off" className="cms-input font-mono-data min-w-0 flex-1 text-xs" placeholder={item.placeholder} value={item.value} onChange={(e) => item.setValue(e.target.value)} />
                      <button type="button" className="cms-btn cms-btn-danger-outline cms-btn-sm shrink-0" disabled={savingSecrets || !item.configured} onClick={() => void handleClearSecret(item.field)}>清除</button>
                    </div>
                  </div>
                ))}
              </div>
              <div className="cms-card-inset flex min-w-0 flex-col gap-2.5 p-3.5" data-testid="rclone-gdrive-vault-card">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label htmlFor="vault-rclone_gdrive_conf" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                    Google Drive 常驻免授权冷热同步凭据（纯 Python Drive API v3 · 零 rclone / 零 FUSE）
                  </label>
                  <div className="flex items-center gap-2">
                    <span
                      className={`cms-badge ${
                        secretsStatus?.rclone_gdrive_configured
                          ? secretsStatus?.rclone_gdrive_api_ready
                            ? 'cms-badge-success'
                            : 'cms-badge-warning'
                          : 'cms-badge-neutral'
                      }`}
                    >
                      {secretsStatus?.rclone_gdrive_configured
                        ? secretsStatus?.rclone_gdrive_api_ready
                          ? 'Drive API v3 直连已启用'
                          : '旧版默认 Client（自动降级原生冷仓）'
                        : '未配置（Colab 原生冷仓同步）'}
                    </span>
                    <button
                      type="button"
                      className="cms-btn cms-btn-danger-outline cms-btn-sm shrink-0"
                      disabled={savingSecrets || !secretsStatus?.rclone_gdrive_configured}
                      onClick={() => void handleClearSecret('rclone_gdrive_conf')}
                    >
                      清除
                    </button>
                  </div>
                </div>
                <div className="font-mono-data truncate text-xs" style={{ color: 'var(--text-secondary)' }}>
                  当前配置：{secretsStatus?.rclone_gdrive_masked || '—'}
                </div>
                {secretsStatus?.rclone_gdrive_configured && !secretsStatus?.rclone_gdrive_api_ready && (
                  <div
                    className="rounded-md px-3 py-2 text-xs leading-relaxed"
                    style={{
                      backgroundColor: 'var(--status-warning-bg, rgba(245, 158, 11, 0.12))',
                      color: 'var(--status-warning-text, var(--text-primary))',
                      border: '1px solid var(--status-warning-border, rgba(245, 158, 11, 0.35))',
                    }}
                  >
                    <strong>检测到旧版 rclone 默认 OAuth Client：</strong>Google Colab 已查杀运行中的{' '}
                    <code className="font-mono-data">rclone</code> 进程，因此系统现已彻底移除远端 rclone
                    并改为纯 Python 官方 Drive API v3。重启实例时将自动安全降级为「Colab 原生冷仓库同步模式」（同样在本地
                    NVMe SSD 推理 + HF 自动多级分目录备份，不会被 Colab 查杀）。如需 7×24 免点击授权自动重拉，请补充自有 GCP{' '}
                    <code className="font-mono-data">client_id</code> / <code className="font-mono-data">client_secret</code>{' '}
                    并保存。
                  </div>
                )}
                <div
                  className="space-y-2 rounded-lg p-3"
                  style={{ backgroundColor: 'var(--bg-subtle)', border: '1px solid var(--border-subtle)' }}
                  data-testid="gdrive-oauth-oneclick-box"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>
                      推荐：网页一键绑定自有 Google OAuth Client（免装 rclone / 零命令 / 永久免重授）
                    </span>
                  </div>
                  <div className="flex flex-col gap-1">
                    <span className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
                      第 1 步：在 Google Cloud Console「创建 OAuth 客户端 → Web 应用 → 已获授权的重定向 URI」添加此回调地址：
                    </span>
                    <div className="flex items-center gap-2">
                      <input
                        type="text"
                        readOnly
                        aria-label="Google OAuth 已获授权的重定向 URI"
                        className="cms-input font-mono-data min-w-0 flex-1 text-xs"
                        value={gdriveOAuthRedirectUri}
                      />
                      <button
                        type="button"
                        className="cms-btn cms-btn-secondary cms-btn-sm shrink-0"
                        onClick={() => void handleCopyRedirectUri()}
                      >
                        {redirectCopied ? <Check size={13} aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
                        <span>{redirectCopied ? '已复制' : '复制 URI'}</span>
                      </button>
                    </div>
                  </div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    <div className="flex min-w-0 flex-col gap-1">
                      <label htmlFor="gdrive-oauth-client-id" className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                        客户端 ID (Client ID)
                      </label>
                      <input
                        id="gdrive-oauth-client-id"
                        type="text"
                        autoComplete="off"
                        spellCheck={false}
                        className="cms-input font-mono-data w-full text-xs"
                        placeholder="xxxx.apps.googleusercontent.com"
                        value={oauthClientId}
                        onChange={(e) => { setSecretsErr(null); setOauthClientId(e.target.value); }}
                      />
                    </div>
                    <div className="flex min-w-0 flex-col gap-1">
                      <label htmlFor="gdrive-oauth-client-secret" className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
                        客户端密钥 (Client Secret)
                      </label>
                      <input
                        id="gdrive-oauth-client-secret"
                        type="password"
                        autoComplete="off"
                        spellCheck={false}
                        className="cms-input font-mono-data w-full text-xs"
                        placeholder="GOCSPX-..."
                        value={oauthClientSecret}
                        onChange={(e) => { setSecretsErr(null); setOauthClientSecret(e.target.value); }}
                      />
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
                    <span className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
                      第 2 步：在 Google Auth Platform「目标对象」点「发布应用（正式版）」，并确认启用 Google Drive API，然后点右侧按钮一次授权即可永久生效。
                    </span>
                    <button
                      type="button"
                      data-testid="gdrive-oauth-start-btn"
                      className="cms-btn cms-btn-primary cms-btn-sm min-h-[40px] shrink-0 sm:min-h-0"
                      disabled={startingOauth || !oauthClientId.trim() || !oauthClientSecret.trim()}
                      onClick={() => void handleStartGDriveOAuth()}
                    >
                      <span>{startingOauth ? '正在跳转 Google 授权…' : '一键前往 Google 授权并自动保存'}</span>
                    </button>
                  </div>
                </div>
                <textarea
                  id="vault-rclone_gdrive_conf"
                  name="rclone_gdrive_conf"
                  rows={4}
                  autoComplete="off"
                  autoCorrect="off"
                  autoCapitalize="none"
                  spellCheck={false}
                  aria-describedby="vault-rclone-hint"
                  className="cms-input font-mono-data min-h-[88px] w-full resize-y text-xs leading-relaxed"
                  placeholder={'粘贴含自定义 client_id + client_secret 的 [gdrive] INI 配置、{"client_id":...,"client_secret":...,"refresh_token":...} JSON，或 Service Account JSON…'}
                  value={rcloneConfInput}
                  onChange={(e) => { setSecretsErr(null); setRcloneConfInput(e.target.value); }}
                />
                <div id="vault-rclone-hint" className="space-y-1.5 text-xs leading-relaxed" style={{ color: 'var(--text-muted)' }}>
                  <p className="m-0">
                    Colab 远端<strong>绝不下载也不运行任何 <code className="font-mono-data">rclone</code> 进程或 FUSE 挂载</strong>：热推理与微调全程跑在 Colab 本地高速 NVMe SSD，后台纯 Python 守护进程每 35 秒自动同步产出/工作流/微调检查点回 <code className="font-mono-data">MyDrive/&lt;目标目录&gt;</code>，且从 Hugging Face 下载的模型会自动按分类与仓库分目录备份（<code className="font-mono-data">models/comfyui/&lt;类型&gt;/&lt;作者&gt;/&lt;仓库&gt;/</code>、<code className="font-mono-data">models/llm/gguf/&lt;作者&gt;/&lt;仓库&gt;/</code>、<code className="font-mono-data">models/tts/&lt;作者&gt;/&lt;仓库&gt;/</code>）。
                  </p>
                  <details>
                    <summary className="cursor-pointer select-none font-medium" style={{ color: 'var(--text-secondary)' }}>
                      查看 2 分钟配置自有 OAuth Client / Service Account 步骤（开启免手动授权 24h 重拉）
                    </summary>
                    <ol className="mb-0 mt-1.5 list-decimal space-y-1 pl-4">
                      <li>在 Google Cloud Console 启用 <strong>Google Drive API</strong>，创建一个 <strong>Desktop App</strong> OAuth Client（将 OAuth Consent Screen 设为 <strong>Production</strong> 可使 Refresh Token 永久有效），记录 <code className="font-mono-data">client_id</code> 与 <code className="font-mono-data">client_secret</code>。</li>
                      <li>在本地电脑通过 <code className="font-mono-data">rclone authorize &quot;drive&quot; &quot;&lt;CLIENT_ID&gt;&quot; &quot;&lt;CLIENT_SECRET&gt;&quot;</code>（或 Google OAuth Playground）获取 <code className="font-mono-data">refresh_token</code>，将包含 <code className="font-mono-data">client_id</code>、<code className="font-mono-data">client_secret</code> 与 <code className="font-mono-data">refresh_token</code> 的 INI 或 JSON 粘贴到上方并点击「保存密钥」。</li>
                      <li>若暂不配置自有 OAuth Client，直接点击上方「清除」即可在启动时自动使用 <strong>Colab 官方原生冷仓库同步</strong>（一次点击授权，同样享本地 SSD 高速推理与 HF 多级分目录自动备份）。</li>
                    </ol>
                  </details>
                </div>
              </div>
              <Banner msg={secretsMsg} kind="success" /><Banner msg={secretsErr} kind="danger" />
              <div className="flex justify-end"><button type="submit" className="cms-btn cms-btn-primary min-h-[44px] w-full sm:min-h-0 sm:w-auto" disabled={savingSecrets}><span>{savingSecrets ? '保存中…' : '保存密钥'}</span></button></div>
            </form>
          </section>

          <section className="cms-card p-4 sm:p-6">
            <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
              <div className="min-w-0 space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <KeyRound size={18} strokeWidth={1.75} aria-hidden="true" />
                  <h2 className="m-0 text-base font-semibold" style={{ color: 'var(--text-primary)' }}>API 推理密钥管理</h2>
                  <span className="cms-badge cms-badge-neutral tabular-nums">生效 {activeKeyCount} / 共 {keys.length}</span>
                </div>
                <p className="m-0 text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                  支持<strong>全局通用</strong>或按<strong>工作流 / 模型 / GPU 实例</strong>三维度精细授权分发给同事，且可随时点击「调整权限」即时生效（无需更换明文密钥）。
                </p>
              </div>
              <div className="flex w-full flex-wrap items-center gap-2 sm:w-auto">
                {inactiveKeyCount > 0 && (
                  <button
                    type="button"
                    className="cms-btn cms-btn-danger-outline min-h-[44px] flex-1 sm:min-h-0 sm:flex-initial"
                    data-testid="prune-inactive-keys-btn"
                    disabled={pruningKeys}
                    onClick={() => setPruneConfirmOpen(true)}
                  >
                    <Trash2 size={14} strokeWidth={1.75} aria-hidden="true" />
                    <span>清理失效密钥 ({inactiveKeyCount})</span>
                  </button>
                )}
                <button type="button" className="cms-btn cms-btn-secondary min-h-[44px] flex-1 sm:min-h-0 sm:flex-initial" onClick={() => void loadKeysAndSecrets()} disabled={loadingKeys}><RefreshCw size={15} strokeWidth={1.75} className={loadingKeys ? 'animate-spin' : undefined} aria-hidden="true" /><span>{loadingKeys ? '刷新中…' : '刷新列表'}</span></button>
              </div>
            </div>
            <form onSubmit={(e) => void handleCreateKey(e)} className="cms-card-inset mb-5 space-y-4 p-4">
              <div className="grid grid-cols-1 items-end gap-4 sm:grid-cols-12">
                <div className="flex min-w-0 flex-col gap-1.5 sm:col-span-4"><label htmlFor="key-name-input" className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>密钥名称</label><input id="key-name-input" name="key_name" type="text" autoComplete="off" spellCheck={false} className="cms-input w-full" required value={keyName} onChange={(e) => setKeyName(e.target.value)} placeholder="例如：同事A-动画工作流专用" /></div>
                <div className="flex min-w-0 flex-col gap-1.5 sm:col-span-2"><label htmlFor="key-rpm-input" className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>限流 (RPM)</label><input id="key-rpm-input" name="rpm_limit" type="number" inputMode="numeric" className="cms-input tabular-nums w-full" min={1} max={6000} required value={rpmLimit} onChange={(e) => setRpmLimit(e.target.value)} /></div>
                <div className="flex min-w-0 flex-col gap-1.5 sm:col-span-3">
                  <label htmlFor="key-ttl-select" className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>有效期</label>
                  <select id="key-ttl-select" name="expires_in_hours" className="cms-select w-full" value={keyTtlHours} onChange={(e) => setKeyTtlHours(e.target.value)}>
                    {KEY_TTL_OPTIONS.map((opt) => <option key={opt.value || 'never'} value={opt.value}>{opt.label}</option>)}
                  </select>
                </div>
                <div className="sm:col-span-3"><button type="submit" className="cms-btn cms-btn-primary min-h-[44px] w-full" disabled={creatingKey}><Plus size={16} strokeWidth={1.75} aria-hidden="true" /><span>{creatingKey ? '创建中…' : '创建密钥'}</span></button></div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-3" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="flex min-w-0 flex-wrap items-center gap-1.5 text-xs">
                  <span className="font-medium" style={{ color: 'var(--text-secondary)' }}>当前新建权限：</span>
                  {summarizeApiKeyScope({ ...createScope, is_scoped: isScopedValue(createScope) }).map((b) => (
                    <span key={b.key} className={`cms-badge ${b.badgeClass}`} title={b.title}>{b.label}</span>
                  ))}
                </div>
                <button
                  type="button"
                  aria-expanded={createScopeExpanded}
                  aria-controls="create-key-scope-panel"
                  className="cms-btn cms-btn-secondary cms-btn-sm shrink-0"
                  data-testid="toggle-create-key-scope-btn"
                  onClick={() => setCreateScopeExpanded((v) => !v)}
                >
                  <SlidersHorizontal size={13} strokeWidth={1.75} aria-hidden="true" />
                  <span>{createScopeExpanded ? '收起权限配置' : '配置实例 / 模型 / 工作流权限'}</span>
                  {createScopeExpanded ? <ChevronUp size={13} aria-hidden="true" /> : <ChevronDown size={13} aria-hidden="true" />}
                </button>
              </div>

              {createScopeExpanded && (
                <div id="create-key-scope-panel" className="pt-1">
                  <ApiKeyScopeEditor
                    key={createScopeNonce}
                    value={createScope}
                    onChange={setCreateScope}
                    runtimes={runtimes}
                    catalog={catalog}
                    workflows={workflowsForScope}
                    disabled={creatingKey}
                    compact
                  />
                </div>
              )}
            </form>
            <Banner msg={keyNotice} kind="success" className="mb-4" />
            <Banner msg={keyError} kind="danger" className="mb-4" />
            {keys.length === 0 ? <p className="m-0 py-6 text-center text-sm" style={{ color: 'var(--text-secondary)' }}>{loadingKeys ? '正在加载 API 密钥列表…' : '暂无已创建的 API 密钥。'}</p> : (
              <div tabIndex={0} role="region" aria-label="API 密钥列表" className="table-wrapper">
                <table className="cms-table keys-table">
                  <thead><tr><th scope="col">名称</th><th scope="col">密钥前缀</th><th scope="col">权限范围</th><th scope="col">限流 (RPM)</th><th scope="col">状态</th><th scope="col">有效期</th><th scope="col">创建时间</th><th scope="col">最近使用</th><th scope="col">操作</th></tr></thead>
                  <tbody>
                    {keys.map((k) => {
                      const st = resolveKeyStatus(k);
                      const stMeta = KEY_STATUS_META[st];
                      const scopeBadges = summarizeApiKeyScope(k);
                      return (
                        <tr key={k.id}>
                          <th scope="row">{k.name}</th>
                          <td className="font-mono-data">{k.key_prefix}</td>
                          <td>
                            <div className="flex flex-wrap gap-1">
                              {scopeBadges.map((b) => (
                                <span key={b.key} className={`cms-badge ${b.badgeClass}`} title={b.title}>{b.label}</span>
                              ))}
                            </div>
                          </td>
                          <td className="tabular-nums">{k.rpm_limit}</td>
                          <td><span className={`cms-badge ${stMeta.badgeClass}`}>{stMeta.label}</span></td>
                          <td className="tabular-nums text-xs" style={{ color: st === 'expired' ? 'var(--warning-text)' : 'var(--text-secondary)' }}>
                            {k.expires_at ? formatDateTime(k.expires_at) : '永不过期'}
                          </td>
                          <td className="tabular-nums text-xs">{formatDateTime(k.created_at)}</td>
                          <td className="tabular-nums text-xs">{formatDateTime(k.last_used_at)}</td>
                          <td>
                            <div className="flex flex-wrap items-center gap-1.5">
                              {st !== 'revoked' && (
                                <button
                                  type="button"
                                  className="cms-btn cms-btn-secondary cms-btn-sm"
                                  data-testid={`edit-key-scope-${k.id}`}
                                  onClick={() => openEditKey(k)}
                                >
                                  <SlidersHorizontal size={13} strokeWidth={1.75} aria-hidden="true" />
                                  <span>调整权限</span>
                                </button>
                              )}
                              {st === 'active' ? (
                                <button type="button" className="cms-btn cms-btn-danger-outline cms-btn-sm" onClick={() => setRevokeTarget(k)}><Trash2 size={14} strokeWidth={1.75} aria-hidden="true" /><span>吊销</span></button>
                              ) : (
                                <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" data-testid={`delete-key-record-${k.id}`} onClick={() => setDeleteKeyTarget(k)}><Trash2 size={14} strokeWidth={1.75} aria-hidden="true" /><span>删除记录</span></button>
                              )}
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <section className="cms-card p-4 sm:p-6" data-testid="llm-api-connect-section">
            <LlmApiConnectPanel runtimes={runtimes} catalog={catalog} publicBaseUrl={publicBaseUrl} canManageKeys={canManageKeys} onKeyCreated={() => { void loadKeysAndSecrets(); }} />
          </section>
        </div>
      )}

      {canManageSettings && activeSubTab === 'catalog' && (
        <div role="tabpanel" id={`${subTabBaseId}-panel-catalog`} aria-labelledby={`${subTabBaseId}-tab-catalog`} className="flex min-w-0 flex-col gap-5">
          <TrackerSyncSection onCatalogUpdated={onCatalogUpdated} />

          <section className="cms-card p-4 sm:p-6">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2"><Layers size={18} strokeWidth={1.75} aria-hidden="true" /><h2 className="m-0 text-base font-semibold" style={{ color: 'var(--text-primary)' }}>模型目录更新与批量 JSON 导入</h2></div>
              <button type="button" className="cms-btn cms-btn-secondary min-h-[44px] w-full sm:min-h-0 sm:w-auto" onClick={() => { void navigator.clipboard.writeText(SAMPLE_CATALOG_MODEL_JSON).then(() => { setPromptCopied(true); window.setTimeout(() => setPromptCopied(false), 2500); }).catch(() => {}); }}>
                {promptCopied ? <Check size={15} strokeWidth={1.75} aria-hidden="true" /> : <Copy size={15} strokeWidth={1.75} aria-hidden="true" />}<span>{promptCopied ? '已复制 JSON 示例模板' : '复制 JSON 示例模板'}</span>
              </button>
            </div>
            <div className="mb-5"><HfModelSearchCombobox canManageCatalog={canManageSettings} existingModelIds={(catalog?.models ?? []).map((m) => m.id)} submitLabel="加入模型目录" onModelImported={(nextCatalog, spec) => { onCatalogUpdated(nextCatalog); setCatalogImportErr(null); setCatalogImportMsg(`已通过 Hugging Face 搜索导入模型：${spec.display_name} (${spec.id})`); }} /></div>
            <form onSubmit={(e) => void handleImportCatalog(e)} className="flex flex-col gap-3.5">
              <div className="flex flex-col gap-1.5"><label htmlFor="catalog-import-json" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>粘贴模型规格 JSON 数组</label><textarea id="catalog-import-json" name="catalog_json" rows={4} className="cms-input cms-textarea font-mono-data w-full text-xs" placeholder='[{"id":"qwen3-14b-instruct-gguf","display_name":"Qwen3 14B Instruct",...}]' value={catalogJson} onChange={(e) => setCatalogJson(e.target.value)} /></div>
              <Banner msg={catalogImportMsg} kind="success" /><Banner msg={catalogImportErr} kind="danger" />
              <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <span className="tabular-nums text-xs" style={{ color: 'var(--text-secondary)' }}>当前目录共 {catalog?.models.length ?? 0} 个模型（其中自定义导入 {customModels.length} 个）</span>
                <button type="submit" className="cms-btn cms-btn-primary min-h-[44px] w-full sm:min-h-0 sm:w-auto" disabled={importingCatalog || !catalogJson.trim()} data-testid="import-catalog-btn"><Plus size={15} strokeWidth={1.75} aria-hidden="true" /><span>{importingCatalog ? '导入中…' : '导入 / 更新模型表单'}</span></button>
              </div>
            </form>
            {customModels.length > 0 && (
              <div className="mt-5 border-t pt-4" style={{ borderColor: 'var(--border-subtle)' }}>
                <h3 className="m-0 mb-2.5 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>已导入自定义模型（{customModels.length}）</h3>
                <ul className="m-0 flex list-none flex-col gap-2 p-0">
                  {customModels.map((m) => (
                    <li key={m.id} className="cms-card-inset flex min-w-0 flex-wrap items-center justify-between gap-2.5 px-3 py-2.5 text-xs">
                      <div className="min-w-0 flex-1"><span className="font-semibold" style={{ color: 'var(--text-primary)' }}>{m.display_name}</span> <span className="font-mono-data break-all sm:break-normal" style={{ color: 'var(--text-secondary)' }}>({m.id} · {m.kind} · {m.vram_gb} GB{m.release_date ? ` · ${m.release_date}` : ''})</span></div>
                      <button type="button" className="cms-btn cms-btn-danger-outline cms-btn-sm shrink-0" onClick={() => void handleDeleteCustomModel(m.id)}><Trash2 size={13} strokeWidth={1.75} aria-hidden="true" /><span>移除</span></button>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </section>

          <section className="cms-card p-4 sm:p-6">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2"><Workflow size={18} strokeWidth={1.75} aria-hidden="true" /><h2 className="m-0 text-base font-semibold" style={{ color: 'var(--text-primary)' }}>ComfyUI 模型工作流、节点与权重下载配置</h2></div>
              <span className="cms-badge cms-badge-neutral">默认预装 Manager · VHS · GGUF</span>
            </div>
            {comfyModels.length === 0 ? <p className="m-0 py-4 text-sm" style={{ color: 'var(--text-secondary)' }}>当前目录暂无使用 ComfyUI 引擎的模型。</p> : (
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {comfyModels.map((m) => (
                  <div key={m.id} className="cms-card-inset flex min-w-0 flex-col justify-between gap-3 p-3.5 text-xs sm:flex-row sm:items-center">
                    <div className="min-w-0 flex-1 space-y-1.5">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>{m.display_name}</span><span className="cms-badge cms-badge-neutral">{m.kind}</span>
                        <span className={`cms-badge ${m.comfy_workflow_json ? 'cms-badge-success' : 'cms-badge-neutral'}`}>{m.comfy_workflow_json ? '自定义工作流' : m.comfy_workflow_template ?? '通用模板'}</span>
                        {(m.custom_nodes?.length ?? 0) > 0 && <span className="cms-badge cms-badge-info tabular-nums">节点 {m.custom_nodes?.length}</span>}
                        {(m.hf_files?.length ?? 0) > 0 && <span className="cms-badge cms-badge-info tabular-nums">权重 {m.hf_files?.length}</span>}
                      </div>
                      <div className="font-mono-data truncate" style={{ color: 'var(--text-secondary)' }} title={m.id}>{m.id}</div>
                    </div>
                    <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm w-full shrink-0 sm:w-auto" data-testid={`config-comfy-${m.id}`} onClick={() => setComfyConfigModel(m)}><Workflow size={13} strokeWidth={1.75} aria-hidden="true" /><span>配置工作流与节点</span></button>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      )}

      {canManageSettings && activeSubTab === 'system' && (
        <div role="tabpanel" id={`${subTabBaseId}-panel-system`} aria-labelledby={`${subTabBaseId}-tab-system`} className="grid min-w-0 grid-cols-1 gap-5 lg:grid-cols-12">
          <section className="cms-card p-4 sm:p-6 lg:col-span-6">
            <div className="mb-5 flex items-center gap-2"><Settings size={18} strokeWidth={1.75} aria-hidden="true" /><h2 className="m-0 text-base font-semibold" style={{ color: 'var(--text-primary)' }}>系统并发与会话超时设置</h2></div>
            <form onSubmit={(e) => void handleSaveSettings(e)} className="flex flex-col gap-4">
              {/* Prominent Concurrent GPU Slot Limit Control (Default 5, Adjustable 1-10) */}
              <div className="cms-card-inset space-y-2.5 p-3.5" data-testid="setting-max-gpus-control">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label htmlFor="setting-max-gpus" className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
                    最大并发 GPU 槽位上限 (1–10)
                  </label>
                  <span className="cms-badge cms-badge-info font-mono-data">
                    当前活跃 {quota?.active_gpu_count ?? 0} / 上限 {maxConcurrentGpus || '5'} 槽
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    className="cms-btn cms-btn-secondary cms-btn-sm font-mono-data"
                    aria-label="减少并发槽位上限"
                    disabled={(Number(maxConcurrentGpus) || 5) <= 1}
                    onClick={() => setMaxConcurrentGpus(String(Math.max(1, (Number(maxConcurrentGpus) || 5) - 1)))}
                  >
                    −
                  </button>
                  <input
                    id="setting-max-gpus"
                    name="max_concurrent_gpus"
                    type="number"
                    inputMode="numeric"
                    className="cms-input font-mono-data text-center"
                    style={{ inlineSize: '4.5rem' }}
                    min={1}
                    max={10}
                    required
                    value={maxConcurrentGpus}
                    onChange={(e) => setMaxConcurrentGpus(e.target.value)}
                  />
                  <button
                    type="button"
                    className="cms-btn cms-btn-secondary cms-btn-sm font-mono-data"
                    aria-label="增加并发槽位上限"
                    disabled={(Number(maxConcurrentGpus) || 5) >= 10}
                    onClick={() => setMaxConcurrentGpus(String(Math.min(10, (Number(maxConcurrentGpus) || 5) + 1)))}
                  >
                    +
                  </button>
                  <div className="ms-auto flex flex-wrap items-center gap-1" role="group" aria-label="快捷槽位预设">
                    {[3, 5, 8, 10].map((presetVal) => {
                      const active = Number(maxConcurrentGpus) === presetVal;
                      return (
                        <button
                          key={presetVal}
                          type="button"
                          aria-pressed={active}
                          data-testid={`setting-max-gpus-preset-${presetVal}`}
                          onClick={() => setMaxConcurrentGpus(String(presetVal))}
                          className={`cms-btn cms-btn-sm font-mono-data ${active ? 'cms-btn-primary' : 'cms-btn-secondary'}`}
                        >
                          {presetVal === 5 ? '5 (默认)' : String(presetVal)}
                        </button>
                      );
                    })}
                  </div>
                </div>
                <p className="m-0 text-xs" style={{ color: 'var(--text-muted)' }}>
                  默认上限 5 槽位，本地隧道端口池支持最多 10 台三引擎实例并发；保存后立即热生效，无需重启服务。
                </p>
              </div>
              {[
                { id: 'setting-idle-timeout', name: 'default_idle_timeout_sec', label: '默认空闲自动回收超时 (秒)', min: 60, max: 14400, val: idleTimeoutSec, set: setIdleTimeoutSec },
                { id: 'setting-hard-ceiling', name: 'hard_session_ceiling_sec', label: '单次会话硬上限 (秒)', min: 300, max: 43200, val: hardCeilingSec, set: setHardCeilingSec },
              ].map((f) => (
                <div key={f.id} className="flex flex-col gap-1.5"><label htmlFor={f.id} className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>{f.label}</label><input id={f.id} name={f.name} type="number" inputMode="numeric" className="cms-input tabular-nums w-full" min={f.min} max={f.max} required value={f.val} onChange={(e) => f.set(e.target.value)} /></div>
              ))}
              <fieldset className="m-0 space-y-2.5 rounded-lg p-3" style={{ backgroundColor: 'var(--bg-subtle)', border: '1px solid var(--border-subtle)' }}>
                <legend className="px-1 text-sm font-medium" style={{ color: 'var(--text-primary)' }}>默认抢卡重试策略</legend>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {([
                    ['fixed_count', '按次数自动重试'],
                    ['until_success', '一直重试直到成功'],
                  ] as const).map(([val, lbl]) => {
                    const id = `${subTabBaseId}-default-retry-${val}`;
                    const checked = defaultRetryMode === val;
                    return (
                      <label
                        key={val}
                        htmlFor={id}
                        className="flex cursor-pointer items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium"
                        style={{ backgroundColor: checked ? 'var(--accent-soft-bg)' : 'var(--bg-surface)', color: 'var(--text-primary)', border: `1px solid ${checked ? 'var(--accent)' : 'var(--border-subtle)'}` }}
                      >
                        <input id={id} type="radio" name="default_provision_retry_mode" value={val} checked={checked} onChange={() => setDefaultRetryMode(val)} />
                        <span>{lbl}</span>
                      </label>
                    );
                  })}
                </div>
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div className="flex flex-col gap-1.5">
                    <label htmlFor="setting-default-max-retries" className="text-xs font-medium" style={{ color: 'var(--text-primary)' }}>默认重试次数 (0–500)</label>
                    <input id="setting-default-max-retries" name="default_provision_max_retries" type="number" inputMode="numeric" className="cms-input tabular-nums w-full" min={0} max={500} required value={defaultMaxRetries} onChange={(e) => setDefaultMaxRetries(e.target.value)} />
                  </div>
                  <div className="flex flex-col gap-1.5">
                    <label htmlFor="setting-default-retry-interval" className="text-xs font-medium" style={{ color: 'var(--text-primary)' }}>默认固定间隔 (秒，5–120)</label>
                    <input id="setting-default-retry-interval" name="default_provision_retry_interval_sec" type="number" inputMode="numeric" className="cms-input tabular-nums w-full" min={5} max={120} required value={defaultRetryIntervalSec} onChange={(e) => setDefaultRetryIntervalSec(e.target.value)} />
                  </div>
                </div>
              </fieldset>
              <Banner msg={settingsStatus} kind="success" /><Banner msg={settingsError} kind="danger" />
              <button type="submit" className="cms-btn cms-btn-primary mt-1 min-h-[44px] w-full sm:min-h-0 sm:w-auto sm:self-start" disabled={savingSettings}><span>{savingSettings ? '保存中…' : '保存系统配置'}</span></button>
            </form>
          </section>

          <section className="cms-card p-4 sm:p-6 lg:col-span-6">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2"><ShieldAlert size={18} strokeWidth={1.75} aria-hidden="true" /><h2 className="m-0 text-base font-semibold" style={{ color: 'var(--text-primary)' }}>孤立会话巡检与回收</h2></div>
              <span className={`cms-badge tabular-nums ${orphanCount > 0 ? 'cms-badge-warning' : 'cms-badge-neutral'}`}>当前孤立会话：{orphanCount}</span>
            </div>
            <p className="m-0 mb-4 text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>检测后端托管平台中脱离控制面记录的残留 GPU 会话，防止 Compute Units 持续空转扣费。</p>
            <div className="mb-4 grid grid-cols-1 gap-2.5 sm:flex sm:flex-wrap sm:gap-3">
              <button type="button" className="cms-btn cms-btn-secondary min-h-[44px] w-full sm:min-h-0 sm:w-auto" disabled={orphanBusy} onClick={() => void handleOrphanAction(false)}><span>扫描孤立会话</span></button>
              <button type="button" className="cms-btn cms-btn-danger min-h-[44px] w-full sm:min-h-0 sm:w-auto" disabled={orphanBusy} onClick={() => void handleOrphanAction(true)}><span>扫描并回收孤立会话</span></button>
            </div>
            {orphanStatus && <div role="status" className="cms-card-inset mb-4 px-3.5 py-2.5 text-sm" style={{ color: 'var(--text-primary)' }}>{orphanStatus}</div>}
            {orphans.length > 0 && (
              <ul className="m-0 flex list-none flex-col gap-2 p-0">
                {orphans.map((o) => (
                  <li key={o.endpoint_id} className="cms-card-inset flex min-w-0 flex-wrap items-center justify-between gap-2 px-3 py-2.5 text-xs">
                    <div className="min-w-0 flex-1"><div className="font-mono-data truncate font-semibold" style={{ color: 'var(--text-primary)' }} title={o.endpoint_id}>{o.endpoint_id}</div><div style={{ color: 'var(--text-secondary)' }}>{o.gpu_type ?? '未知 GPU'} · {o.reason}</div></div>
                    <div className="flex shrink-0 items-center gap-2">
                      {!o.reaped && canLaunch && (
                        <button type="button" className="cms-btn cms-btn-primary cms-btn-sm min-h-[36px] sm:min-h-0" disabled={orphanBusy || adopting} onClick={() => openAdoptDialog(o)}>
                          <span>接管</span>
                        </button>
                      )}
                      <span className={`cms-badge ${o.reaped ? 'cms-badge-success' : 'cms-badge-warning'}`}>{o.reaped ? '已回收' : '待处理'}</span>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </section>

          <section className="cms-card p-4 sm:p-6 lg:col-span-12">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2"><Cpu size={18} strokeWidth={1.75} aria-hidden="true" /><h2 id={gpuRatesHeadingId} className="m-0 text-base font-semibold" style={{ color: 'var(--text-primary)' }}>GPU 费率校准 (CU/hr)</h2></div>
              <span className="cms-badge cms-badge-neutral">自动实测 + 手动微调</span>
            </div>
            <form aria-labelledby={gpuRatesHeadingId} onSubmit={(e) => void handleSaveGpuRates(e)} className="flex flex-col gap-4">
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
                {gpuRateEntries.map((entry) => {
                  const inputId = `gpu-rate-${entry.rateKey}`, hintId = `gpu-rate-hint-${entry.rateKey}`;
                  const isInvalid = invalidRateKey === entry.rateKey;
                  return (
                    <div key={entry.rateKey} className="cms-card-inset flex min-w-0 flex-col gap-2 p-3.5">
                      <div className="flex items-start justify-between gap-2">
                        <label htmlFor={inputId} className="min-w-0 cursor-pointer text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
                          {entry.displayName}
                        </label>
                        <span className={`cms-badge shrink-0 ${entry.source === 'calibrated' ? 'cms-badge-success' : entry.source === 'custom' ? 'cms-badge-info' : 'cms-badge-neutral'}`}>{entry.source === 'calibrated' ? 'Colab 实测' : entry.source === 'custom' ? '手动自定义' : '2026 参考价'}</span>
                      </div>
                      <div className="flex items-center gap-2">
                        <div className="relative min-w-0 flex-1">
                          <input
                            id={inputId}
                            name={`gpu_rate_${entry.rateKey}`}
                            type="number"
                            inputMode="decimal"
                            step="0.01"
                            min="0.01"
                            max="500"
                            required
                            aria-describedby={hintId}
                            aria-invalid={isInvalid || undefined}
                            className="cms-input font-mono-data tabular-nums w-full pr-16"
                            value={gpuRateInputs[entry.rateKey] ?? entry.cuPerHour.toFixed(2)}
                            onChange={(e) => {
                              setGpuRatesError(null);
                              if (isInvalid) setInvalidRateKey(null);
                              setGpuRateInputs((prev) => ({ ...prev, [entry.rateKey]: e.target.value }));
                            }}
                          />
                          <span aria-hidden="true" className="pointer-events-none absolute inset-y-0 right-3 flex items-center text-xs" style={{ color: 'var(--text-muted)' }}>CU/hr</span>
                        </div>
                        {entry.source !== 'reference' && <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm shrink-0" disabled={savingGpuRates} title={`恢复默认参考价 (${entry.defaultRate.toFixed(2)} CU/hr)`} onClick={() => void handleResetGpuRate({ [entry.rateKey]: null }, `${entry.displayName} 已恢复默认参考费率。`)}><RotateCcw size={14} strokeWidth={1.75} aria-hidden="true" /><span>恢复</span></button>}
                      </div>
                      <p id={hintId} className="m-0 text-xs tabular-nums" style={{ color: 'var(--text-muted)' }}>
                        参考价 {entry.defaultRate.toFixed(2)} CU/hr{entry.isVariant ? ` · 实机 ${entry.vramGb} GB 独立计价` : ''}{entry.updatedAt ? ` · 更新于 ${formatDateTime(entry.updatedAt)}` : ''}
                      </p>
                    </div>
                  );
                })}
              </div>
              <Banner msg={gpuRatesStatus} kind="success" /><Banner msg={gpuRatesError} kind="danger" />
              <div className="flex flex-col gap-2.5 sm:flex-row sm:flex-wrap sm:items-center">
                <button type="submit" className="cms-btn cms-btn-primary min-h-[44px] w-full sm:min-h-0 sm:w-auto" disabled={savingGpuRates}><span>{savingGpuRates ? '保存中…' : '保存 GPU 费率'}</span></button>
                <button type="button" className="cms-btn cms-btn-secondary min-h-[44px] w-full sm:min-h-0 sm:w-auto" disabled={savingGpuRates} onClick={() => { const patch: Partial<Record<GpuRateKey, number | null>> = {}; for (const entry of gpuRateEntries) patch[entry.rateKey] = null; void handleResetGpuRate(patch, '已全部恢复默认参考费率。'); }}><RotateCcw size={14} strokeWidth={1.75} aria-hidden="true" /><span>全部恢复默认参考价</span></button>
              </div>
            </form>
          </section>
        </div>
      )}

      <ModalSheet open={createdKeyData !== null} title="新 API 密钥已创建（仅显示一次）" size="wide" lightDismiss={false} testId="key-reveal-dialog" onClose={() => { setCreatedKeyData(null); setCopiedTarget(null); }} footer={<button type="button" className="cms-btn cms-btn-primary min-h-[44px] w-full sm:min-h-0 sm:w-auto" autoFocus onClick={() => { setCreatedKeyData(null); setCopiedTarget(null); }}>我已保存，关闭窗口</button>}>
        <div className="flex min-w-0 flex-col gap-4 text-sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="space-y-1">
              <p className="m-0 leading-relaxed" style={{ color: 'var(--text-secondary)' }}>请立即妥善保存此明文密钥。关闭此窗口后，系统将不再显示完整密钥内容。</p>
              <p className="m-0 text-xs tabular-nums" style={{ color: 'var(--text-muted)' }}>
                权限：{createdKeyData ? formatScopeOneLiner(createdKeyData.key) : '全局通用'} · 有效期：{createdKeyData?.key.expires_at ? formatDateTime(createdKeyData.key.expires_at) : '永不过期'}
              </p>
            </div>
            <div role="group" aria-label="示例代码类型" className="cms-segmented shrink-0">
              <button type="button" aria-pressed={revealSnippetKind === 'chat'} className="cms-segmented-btn" onClick={() => setRevealSnippetKind('chat')}>对话 LLM (/v1/chat/completions)</button>
              <button type="button" aria-pressed={revealSnippetKind === 'image'} className="cms-segmented-btn" onClick={() => setRevealSnippetKind('image')}>文生图 (/v1/images/generations)</button>
            </div>
          </div>
          {([
            { key: 'key', label: `API 密钥 (${createdKeyData?.key.name ?? ''})`, btn: '复制密钥', text: plaintextKey },
            { key: 'curl', label: 'cURL 调用示例', btn: '复制 cURL', text: curlSnippet },
            { key: 'python', label: 'OpenAI Python SDK 示例', btn: '复制 Python', text: pythonSnippet },
          ] as const).map((item) => (
            <div key={item.key} className="min-w-0">
              <div className="mb-1.5 flex items-center justify-between gap-2">
                <span className="min-w-0 truncate font-medium" style={{ color: 'var(--text-primary)' }}>{item.label}</span>
                <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm shrink-0" onClick={() => void handleCopy(item.text, item.key)}>{copiedTarget === item.key ? <Check size={14} strokeWidth={1.75} aria-hidden="true" /> : <Copy size={14} strokeWidth={1.75} aria-hidden="true" />}<span>{copiedTarget === item.key ? '已复制' : item.btn}</span></button>
              </div>
              <pre className="cms-card-inset font-mono-data m-0 max-w-full overflow-x-auto whitespace-pre-wrap break-all p-3 text-xs leading-relaxed" style={{ color: 'var(--text-primary)' }}>{item.text}</pre>
            </div>
          ))}
        </div>
      </ModalSheet>

      <ModalSheet
        open={editKeyTarget !== null}
        title="调整 API 密钥权限与配额"
        subtitle={editKeyTarget ? `${editKeyTarget.name} · ${editKeyTarget.key_prefix}…（保存后下次请求立即生效，无需更换明文密钥）` : undefined}
        size="wide"
        busy={savingEditKey}
        dirty={Boolean(editKeyTarget)}
        testId="edit-key-scope-dialog"
        onClose={() => { if (!savingEditKey) setEditKeyTarget(null); }}
        footer={(
          <>
            <button type="button" className="cms-btn cms-btn-secondary min-h-[44px] w-full sm:min-h-0 sm:w-auto" disabled={savingEditKey} onClick={() => setEditKeyTarget(null)}>取消</button>
            <button type="submit" form="edit-key-scope-form" className="cms-btn cms-btn-primary min-h-[44px] w-full sm:min-h-0 sm:w-auto" disabled={savingEditKey}>
              <span>{savingEditKey ? '保存中…' : '保存权限变更'}</span>
            </button>
          </>
        )}
      >
        <form id="edit-key-scope-form" onSubmit={(e) => void handleSaveEditKey(e)} className="flex flex-col gap-4 text-sm">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-12">
            <div className="flex min-w-0 flex-col gap-1.5 sm:col-span-5">
              <label htmlFor="edit-key-name-input" className="text-xs font-medium" style={{ color: 'var(--text-primary)' }}>密钥名称</label>
              <input
                id="edit-key-name-input"
                type="text"
                required
                maxLength={100}
                autoComplete="off"
                spellCheck={false}
                className="cms-input w-full"
                value={editKeyName}
                onChange={(e) => { setEditKeyError(null); setEditKeyName(e.target.value); }}
              />
            </div>
            <div className="flex min-w-0 flex-col gap-1.5 sm:col-span-3">
              <label htmlFor="edit-key-rpm-input" className="text-xs font-medium" style={{ color: 'var(--text-primary)' }}>限流 (RPM)</label>
              <input
                id="edit-key-rpm-input"
                type="number"
                inputMode="numeric"
                required
                min={1}
                max={6000}
                className="cms-input tabular-nums w-full"
                value={editKeyRpm}
                onChange={(e) => { setEditKeyError(null); setEditKeyRpm(e.target.value); }}
              />
            </div>
            <div className="flex min-w-0 flex-col gap-1.5 sm:col-span-4">
              <label htmlFor="edit-key-ttl-select" className="text-xs font-medium" style={{ color: 'var(--text-primary)' }}>有效期调整</label>
              <select
                id="edit-key-ttl-select"
                className="cms-select w-full"
                value={editKeyTtlAction}
                onChange={(e) => setEditKeyTtlAction(e.target.value as 'keep' | 'never' | '24' | '168' | '720' | '2160')}
              >
                <option value="keep">
                  保持当前（{editKeyTarget?.expires_at ? formatDateTime(editKeyTarget.expires_at) : '永不过期'}）
                </option>
                <option value="never">改为永不过期</option>
                <option value="24">从现在起重设 24 小时</option>
                <option value="168">从现在起重设 7 天</option>
                <option value="720">从现在起重设 30 天</option>
                <option value="2160">从现在起重设 90 天</option>
              </select>
            </div>
          </div>

          <ApiKeyScopeEditor
            key={editKeyNonce}
            value={editKeyScope}
            onChange={setEditKeyScope}
            runtimes={runtimes}
            catalog={catalog}
            workflows={workflowsForScope}
            disabled={savingEditKey}
          />

          <Banner msg={editKeyError} kind="danger" />
        </form>
      </ModalSheet>

      <ConfirmDialog open={revokeTarget !== null} title="确认吊销 API 密钥" confirmLabel="确认吊销" variant="danger" busy={revoking} onConfirm={() => void handleConfirmRevoke()} onClose={() => setRevokeTarget(null)}>
        <p className="m-0">确定要吊销密钥 <strong>{revokeTarget?.name}</strong>（<code className="font-mono-data">{revokeTarget?.key_prefix}</code>）吗？吊销后使用该密钥的所有 <code className="font-mono-data">/v1/*</code> 推理请求将立即返回 HTTP 401。</p>
      </ConfirmDialog>

      <ConfirmDialog open={deleteKeyTarget !== null} title="永久删除失效密钥记录" confirmLabel="永久删除" variant="danger" busy={deletingKey} testId="delete-key-record-dialog" onConfirm={() => void handleConfirmDeleteKey()} onClose={() => setDeleteKeyTarget(null)}>
        <p className="m-0">确定要永久删除失效密钥 <strong>{deleteKeyTarget?.name}</strong>（<code className="font-mono-data">{deleteKeyTarget?.key_prefix}</code>）的记录吗？删除后不可恢复，但不会影响既有作业与工作流历史记录。</p>
      </ConfirmDialog>

      <ConfirmDialog open={pruneConfirmOpen} title="清理全部失效 API 密钥" confirmLabel={`清理 ${inactiveKeyCount} 条记录`} variant="danger" busy={pruningKeys} testId="prune-keys-dialog" onConfirm={() => void handleConfirmPruneKeys()} onClose={() => setPruneConfirmOpen(false)}>
        <p className="m-0">将永久删除当前 <strong>{inactiveKeyCount}</strong> 条已吊销或已过期的 API 密钥记录，所有生效中的密钥不受影响。是否继续？</p>
      </ConfirmDialog>

      <ComfyConfigDialog model={comfyConfigModel} onClose={() => setComfyConfigModel(null)} onSaved={(nextCatalog) => { onCatalogUpdated(nextCatalog); setCatalogImportErr(null); setCatalogImportMsg(comfyConfigModel ? `已保存 ${comfyConfigModel.display_name} 的 ComfyUI 工作流/节点/权重配置` : '已更新 ComfyUI 配置'); }} />

      <ModalSheet
        open={adoptTarget !== null}
        title="接管 Colab 孤儿会话"
        subtitle={adoptTarget ? `${adoptTarget.endpoint_id}${adoptTarget.gpu_type ? ` · ${adoptTarget.gpu_type}` : ''}` : undefined}
        size="default"
        busy={adopting}
        dirty={Boolean(adoptTarget)}
        testId="adopt-orphan-dialog"
        onClose={() => { if (!adopting) setAdoptTarget(null); }}
        footer={(
          <>
            <button type="button" className="cms-btn cms-btn-secondary min-h-[44px] w-full sm:min-h-0 sm:w-auto" disabled={adopting} onClick={() => setAdoptTarget(null)}>取消</button>
            <button type="submit" form="adopt-orphan-form" className="cms-btn cms-btn-primary min-h-[44px] w-full sm:min-h-0 sm:w-auto" disabled={adopting}>
              <span>{adopting ? '正在接管…' : '确认接管并纳管'}</span>
            </button>
          </>
        )}
      >
        <form id="adopt-orphan-form" onSubmit={(e) => void handleConfirmAdopt(e)} className="flex flex-col gap-4 text-sm">
          <div className="cms-card-inset px-3.5 py-2.5 text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
            将复用你在 Colab 网页端或 CLI 已开启的活跃 GPU 实例并打通 SSH 隧道。<strong>若接管或部署中途失败，本站绝不会销毁你的远端 Colab 实例。</strong>
          </div>

          <div className="flex flex-col gap-1.5">
            <label htmlFor="adopt-label-input" className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>实例名称（可选）</label>
            <input id="adopt-label-input" type="text" className="cms-input w-full" maxLength={120} value={adoptLabel} onChange={(e) => setAdoptLabel(e.target.value)} placeholder="例如：网页端 A100" />
          </div>

          <fieldset className="m-0 flex flex-col gap-2 border-0 p-0">
            <legend className="mb-1 text-sm font-medium" style={{ color: 'var(--text-primary)' }}>接管模式</legend>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
              <label className={`cms-card-inset flex cursor-pointer items-start gap-2 p-2.5 ${adoptMode === 'notebook' ? 'ring-2 ring-[var(--accent-primary)]' : ''}`}>
                <input type="radio" name="adopt_mode" checked={adoptMode === 'notebook'} onChange={() => { setAdoptMode('notebook'); setAdoptError(null); }} className="mt-0.5" />
                <span className="flex flex-col gap-0.5">
                  <span className="font-medium" style={{ color: 'var(--text-primary)' }}>笔记本脚本接管（推荐）</span>
                  <span className="text-xs" style={{ color: 'var(--text-secondary)' }}>接入内核直接改脚本并运行（即使无 /colab/ssh 的网页会话也能用）</span>
                </span>
              </label>
              <label className={`cms-card-inset flex cursor-pointer items-start gap-2 p-2.5 ${adoptMode === 'bootstrap' ? 'ring-2 ring-[var(--accent-primary)]' : ''}`}>
                <input type="radio" name="adopt_mode" checked={adoptMode === 'bootstrap'} onChange={() => { setAdoptMode('bootstrap'); setAdoptError(null); }} className="mt-0.5" />
                <span className="flex flex-col gap-0.5">
                  <span className="font-medium" style={{ color: 'var(--text-primary)' }}>完整部署模型</span>
                  <span className="text-xs" style={{ color: 'var(--text-secondary)' }}>执行 bootstrap 安装并打通 SSH 服务隧道</span>
                </span>
              </label>
              <label className={`cms-card-inset flex cursor-pointer items-start gap-2 p-2.5 ${adoptMode === 'attach_only' ? 'ring-2 ring-[var(--accent-primary)]' : ''}`}>
                <input type="radio" name="adopt_mode" checked={adoptMode === 'attach_only'} onChange={() => { setAdoptMode('attach_only'); setAdoptError(null); }} className="mt-0.5" />
                <span className="flex flex-col gap-0.5">
                  <span className="font-medium" style={{ color: 'var(--text-primary)' }}>仅挂载已有服务</span>
                  <span className="text-xs" style={{ color: 'var(--text-secondary)' }}>跳过安装，直接打通已有端口隧道</span>
                </span>
              </label>
            </div>
          </fieldset>

          {adoptMode === 'notebook' ? (
            <div className="space-y-3">
              <div className="cms-card-inset space-y-2 p-3 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label htmlFor="adopt-nb-tpl" className="font-semibold" style={{ color: 'var(--text-primary)' }}>初始化笔记本模板（接管后可随时在线改代码并单格运行）</label>
                  <select
                    id="adopt-nb-tpl"
                    className="cms-input text-xs"
                    value={adoptNotebookId}
                    onChange={(e) => {
                      const nid = e.target.value;
                      setAdoptNotebookId(nid);
                      const found = adoptNotebooks.find((n) => n.id === nid);
                      if (found) setAdoptNotebookCells(found.cells);
                    }}
                  >
                    {adoptNotebooks.map((n) => <option key={n.id} value={n.id}>{n.name}</option>)}
                  </select>
                </div>
                {adoptNotebookCells.length > 0 && (
                  <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                    {adoptNotebookCells.map((cell, idx) => (
                      <label key={cell.id} className="cms-card flex cursor-pointer items-center justify-between gap-2 px-2.5 py-1.5">
                        <span className="flex min-w-0 items-center gap-2">
                          <input
                            type="checkbox"
                            checked={cell.enabled}
                            onChange={(e) => setAdoptNotebookCells((prev) => prev.map((c, i) => (i === idx ? { ...c, enabled: e.target.checked } : c)))}
                          />
                          <span className="truncate font-medium" style={{ color: 'var(--text-primary)' }}>{cell.title}</span>
                        </span>
                        <span className="cms-badge cms-badge-neutral shrink-0 font-mono-data">{cell.kind}</span>
                      </label>
                    ))}
                  </div>
                )}
                <label className="flex cursor-pointer items-center gap-2 pt-1 font-medium" style={{ color: 'var(--text-primary)' }}>
                  <input type="checkbox" checked={adoptRunCellsOnAdopt} onChange={(e) => setAdoptRunCellsOnAdopt(e.target.checked)} />
                  <span>接管时立即执行上述已勾选 Cell（不勾选则安全挂载后跳转工作台按需运行）</span>
                </label>
              </div>
              <GDrivePersistenceFields
                gdriveEnabled={adoptGdriveEnabled}
                onGdriveEnabledChange={setAdoptGdriveEnabled}
                gdriveFolder={adoptGdriveFolder}
                onGdriveFolderChange={setAdoptGdriveFolder}
                gdriveSyncDirs={adoptGdriveSyncDirs}
                onGdriveSyncDirsChange={setAdoptGdriveSyncDirs}
                syncOutputsToVps={adoptSyncToVps}
                onSyncOutputsToVpsChange={setAdoptSyncToVps}
                compact
              />
            </div>
          ) : adoptMode === 'bootstrap' ? (
            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>要部署的模型（可多选，留空则仅启动纯净 ComfyUI）</span>
                <span className="text-xs tabular-nums" style={{ color: 'var(--text-muted)' }}>已选 {adoptModels.length}</span>
              </div>
              <div className="max-h-52 space-y-1.5 overflow-y-auto rounded-lg border p-2" style={{ borderColor: 'var(--border-subtle)' }}>
                {(catalog?.models ?? []).map((m) => {
                  const checked = adoptModels.includes(m.id);
                  const gpuMatch = !adoptTarget?.gpu_type || m.compatible_gpus.includes(adoptTarget.gpu_type as GpuType);
                  return (
                    <label key={m.id} className="cms-card-inset flex cursor-pointer items-center justify-between gap-2 px-2.5 py-2 text-xs">
                      <span className="flex min-w-0 items-center gap-2">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => setAdoptModels((prev) => (checked ? prev.filter((id) => id !== m.id) : [...prev, m.id]))}
                        />
                        <span className="truncate font-medium" style={{ color: 'var(--text-primary)' }}>{m.display_name}</span>
                      </span>
                      <span className="flex shrink-0 items-center gap-1.5">
                        <span className="cms-badge cms-badge-neutral font-mono-data">{m.engine}</span>
                        <span className={`cms-badge tabular-nums ${gpuMatch ? 'cms-badge-info' : 'cms-badge-warning'}`}>{m.vram_gb}G</span>
                      </span>
                    </label>
                  );
                })}
              </div>
              {adoptModels.length > 0 && (
                <label className="flex cursor-pointer items-center gap-2 text-xs" style={{ color: 'var(--text-secondary)' }}>
                  <input type="checkbox" checked={adoptWarmup} onChange={(e) => setAdoptWarmup(e.target.checked)} />
                  <span>启动时预热模型权重（首次推理更快）</span>
                </label>
              )}
              <GDrivePersistenceFields
                gdriveEnabled={adoptGdriveEnabled}
                onGdriveEnabledChange={setAdoptGdriveEnabled}
                gdriveFolder={adoptGdriveFolder}
                onGdriveFolderChange={setAdoptGdriveFolder}
                gdriveSyncDirs={adoptGdriveSyncDirs}
                onGdriveSyncDirsChange={setAdoptGdriveSyncDirs}
                syncOutputsToVps={adoptSyncToVps}
                onSyncOutputsToVpsChange={setAdoptSyncToVps}
                compact
              />
            </div>
          ) : (
            <fieldset className="m-0 flex flex-col gap-2 border-0 p-0">
              <legend className="mb-1 text-sm font-medium" style={{ color: 'var(--text-primary)' }}>要映射的远端服务端口</legend>
              <div className="flex flex-wrap gap-2.5">
                {([
                  { id: 'comfyui' as const, label: 'ComfyUI (:8188)' },
                  { id: 'tts' as const, label: 'TTS Worker (:8190)' },
                  { id: 'llm' as const, label: 'LLM Worker (:8191)' },
                ]).map((eng) => {
                  const checked = adoptEngines.includes(eng.id);
                  return (
                    <label key={eng.id} className="cms-card-inset flex cursor-pointer items-center gap-2 px-3 py-2 text-xs">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => setAdoptEngines((prev) => (checked ? prev.filter((x) => x !== eng.id) : [...prev, eng.id]))}
                      />
                      <span className="font-mono-data" style={{ color: 'var(--text-primary)' }}>{eng.label}</span>
                    </label>
                  );
                })}
              </div>
            </fieldset>
          )}

          <Banner msg={adoptError} kind="danger" />
        </form>
      </ModalSheet>
    </div>
  );
}
