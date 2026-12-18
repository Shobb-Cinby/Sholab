import { useCallback, useEffect, useId, useState, type FormEvent } from 'react';
import { AlertCircle, Edit3, Lock, Plus, RefreshCw, Trash2, UserCheck, UserPlus, UserX, Users } from 'lucide-react';
import { adminClient, AdminApiError } from '../api/adminClient';
import { ALL_PERMISSIONS, PERMISSION_LABELS, ROLE_DEFAULT_PERMISSIONS, type Permission, type SubAccountRole, type UserDTO } from '../types/api';
import { ConfirmDialog } from './ConfirmDialog';
import { ModalSheet } from './ui/ModalSheet';

export interface UsersViewProps { currentUserId?: string | null; }

const formatDateTime = (iso: string | null) => {
  if (!iso) return '—';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString('zh-CN', { hour12: false });
};

function PermissionGrid({ idPrefix, name, legend, selected, colsClass, onToggle }: {
  idPrefix: string; name: string; legend: string; selected: Permission[]; colsClass: string; onToggle: (perm: Permission) => void;
}) {
  return (
    <fieldset className="cms-card-inset m-0 border p-3.5">
      <legend className="px-1 text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>{legend}</legend>
      <div className={`mt-1 grid grid-cols-1 gap-2 ${colsClass}`}>
        {ALL_PERMISSIONS.map((perm) => {
          const inputId = `${idPrefix}-${perm}`, checked = selected.includes(perm);
          return (
            <label key={perm} htmlFor={inputId} className="flex min-h-[44px] cursor-pointer select-none items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition-colors" style={{ backgroundColor: checked ? 'var(--accent-soft-bg)' : 'var(--bg-surface)', border: `1px solid ${checked ? 'var(--accent)' : 'var(--border-subtle)'}`, color: 'var(--text-primary)' }}>
              <input type="checkbox" id={inputId} name={name} value={perm} checked={checked} onChange={() => onToggle(perm)} className="h-4 w-4 shrink-0" />
              <span className="min-w-0 flex-1">{PERMISSION_LABELS[perm]}</span>
            </label>
          );
        })}
      </div>
    </fieldset>
  );
}

const ROLE_OPTIONS = (
  <>
    <option value="operator">operator（启停实例 + 演练场）</option>
    <option value="viewer">viewer（只读实例 + 演练场）</option>
    <option value="admin">admin（全管理权限）</option>
  </>
);

export function UsersView({ currentUserId }: UsersViewProps) {
  const [users, setUsers] = useState<UserDTO[]>([]);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [username, setUsername] = useState('');
  const [displayName, setDisplayName] = useState('');
  const [password, setPassword] = useState('');
  const [role, setRole] = useState<SubAccountRole>('operator');
  const [permissions, setPermissions] = useState<Permission[]>(ROLE_DEFAULT_PERMISSIONS.operator);
  const [creating, setCreating] = useState(false);
  const [editTarget, setEditTarget] = useState<UserDTO | null>(null);
  const [editDisplayName, setEditDisplayName] = useState('');
  const [editRole, setEditRole] = useState<SubAccountRole>('operator');
  const [editPermissions, setEditPermissions] = useState<Permission[]>([]);
  const [editNewPassword, setEditNewPassword] = useState('');
  const [savingEdit, setSavingEdit] = useState(false);
  const [editError, setEditError] = useState<string | null>(null);
  const editFormId = useId();
  const [deleteTarget, setDeleteTarget] = useState<UserDTO | null>(null);
  const [deleting, setDeleting] = useState(false);

  const loadUsers = useCallback(async () => {
    setLoading(true);
    try { setUsers(await adminClient.listUsers()); }
    catch (err) { setErrorMsg(err instanceof AdminApiError ? err.message : '加载账号列表失败'); }
    finally { setLoading(false); }
  }, []);
  useEffect(() => { void loadUsers(); }, [loadUsers]);

  const togglePerm = (setter: React.Dispatch<React.SetStateAction<Permission[]>>, perm: Permission) =>
    setter((prev) => (prev.includes(perm) ? prev.filter((p) => p !== perm) : [...prev, perm]));

  const handleCreateUser = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (creating) return;
    setErrorMsg(null); setStatusMsg(null); setCreating(true);
    try {
      await adminClient.createUser({ username: username.trim(), display_name: displayName.trim() || null, password, role, permissions });
      setUsername(''); setDisplayName(''); setPassword(''); setRole('operator'); setPermissions([...ROLE_DEFAULT_PERMISSIONS.operator]);
      setStatusMsg('子账号已创建并生效。'); await loadUsers();
    } catch (err) { setErrorMsg(err instanceof AdminApiError ? err.message : '创建子账号失败'); }
    finally { setCreating(false); }
  };

  const handleSaveEdit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!editTarget || savingEdit) return;
    setSavingEdit(true); setEditError(null);
    try {
      await adminClient.updateUser(editTarget.id, {
        display_name: editDisplayName.trim() || null,
        ...(editTarget.role !== 'owner' ? { role: editRole, permissions: editPermissions } : {}),
        ...(editNewPassword.trim() ? { new_password: editNewPassword.trim() } : {}),
      });
      setEditTarget(null); setStatusMsg(`账号 ${editTarget.username} 已更新。`); await loadUsers();
    } catch (err) { setEditError(err instanceof AdminApiError ? err.message : '更新账号失败'); }
    finally { setSavingEdit(false); }
  };

  const handleToggleActive = async (user: UserDTO) => {
    setErrorMsg(null); setStatusMsg(null);
    try { await adminClient.updateUser(user.id, { is_active: !user.is_active }); setStatusMsg(`已${user.is_active ? '禁用' : '启用'}账号 ${user.username}。`); await loadUsers(); }
    catch (err) { setErrorMsg(err instanceof AdminApiError ? err.message : '切换账号状态失败'); }
  };

  const handleConfirmDelete = async () => {
    if (!deleteTarget || deleting) return;
    setDeleting(true); setErrorMsg(null); setStatusMsg(null);
    try { await adminClient.deleteUser(deleteTarget.id); setStatusMsg(`已删除子账号 ${deleteTarget.username}。`); setDeleteTarget(null); await loadUsers(); }
    catch (err) { setErrorMsg(err instanceof AdminApiError ? err.message : '删除子账号失败'); setDeleteTarget(null); }
    finally { setDeleting(false); }
  };

  return (
    <div className="flex min-w-0 flex-col gap-5">
      <section className="cms-card p-4 sm:p-6">
        <div className="mb-4 flex items-center gap-2"><UserPlus size={18} strokeWidth={1.75} aria-hidden="true" /><h2 className="m-0 text-base font-semibold" style={{ color: 'var(--text-primary)' }}>创建子账号与权限预设</h2></div>
        <form onSubmit={(e) => void handleCreateUser(e)} className="flex flex-col gap-4">
          <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
            <div className="flex min-w-0 flex-col gap-1.5">
              <label htmlFor="sub-username" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>子账号用户名</label>
              <input id="sub-username" name="username" type="text" required minLength={3} maxLength={64} pattern="^[a-zA-Z0-9_.\-]{3,64}$" autoComplete="username" autoCapitalize="none" autoCorrect="off" spellCheck={false} placeholder="例如：ops_alice" value={username} onChange={(e) => setUsername(e.target.value)} className="cms-input w-full" />
            </div>
            <div className="flex min-w-0 flex-col gap-1.5">
              <label htmlFor="sub-display-name" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>显示名称（可选）</label>
              <input id="sub-display-name" name="display_name" type="text" maxLength={100} placeholder="例如：Alice（视频组）" value={displayName} onChange={(e) => setDisplayName(e.target.value)} className="cms-input w-full" />
            </div>
            <div className="flex min-w-0 flex-col gap-1.5">
              <label htmlFor="sub-password" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>初始密码（至少 8 位）</label>
              <input id="sub-password" name="password" type="password" required minLength={8} autoComplete="new-password" value={password} onChange={(e) => setPassword(e.target.value)} className="cms-input w-full" />
            </div>
            <div className="flex min-w-0 flex-col gap-1.5">
              <label htmlFor="sub-role" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>角色预设</label>
              <select id="sub-role" name="role" value={role} onChange={(e) => { const next = e.target.value as SubAccountRole; setRole(next); setPermissions([...ROLE_DEFAULT_PERMISSIONS[next]]); }} className="cms-select w-full">{ROLE_OPTIONS}</select>
            </div>
          </div>
          <PermissionGrid idPrefix="create-perm" name="permissions" legend="细粒度权限分配（点击可单独开关）" selected={permissions} colsClass="sm:grid-cols-2 lg:grid-cols-3" onToggle={(perm) => togglePerm(setPermissions, perm)} />
          <div className="flex justify-end"><button type="submit" className="cms-btn cms-btn-primary min-h-[44px] w-full sm:min-h-0 sm:w-auto" disabled={creating}><Plus size={16} strokeWidth={1.75} aria-hidden="true" /><span>{creating ? '创建中…' : '创建子账号'}</span></button></div>
        </form>
      </section>

      <section className="cms-card p-4 sm:p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2"><Users size={18} strokeWidth={1.75} aria-hidden="true" /><h2 className="m-0 text-base font-semibold" style={{ color: 'var(--text-primary)' }}>账号与 RBAC 权限列表</h2><span className="cms-badge cms-badge-neutral tabular-nums">共 {users.length} 个账号</span></div>
          <button type="button" className="cms-btn cms-btn-secondary min-h-[44px] w-full sm:min-h-0 sm:w-auto" onClick={() => void loadUsers()} disabled={loading}><RefreshCw size={15} strokeWidth={1.75} className={loading ? 'animate-spin' : undefined} aria-hidden="true" /><span>{loading ? '刷新中…' : '刷新列表'}</span></button>
        </div>
        {statusMsg && <div role="status" className="mb-4 rounded-lg px-3.5 py-2.5 text-sm" style={{ backgroundColor: 'var(--success-bg)', color: 'var(--success-text)', border: '1px solid var(--success-border)' }}>{statusMsg}</div>}
        {errorMsg && <div role="alert" className="mb-4 flex items-center gap-2 rounded-lg px-3.5 py-2.5 text-sm" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}><AlertCircle size={16} strokeWidth={1.75} className="shrink-0" aria-hidden="true" /><span>{errorMsg}</span></div>}
        {users.length === 0 ? <p className="m-0 py-6 text-center text-sm" style={{ color: 'var(--text-secondary)' }}>{loading ? '正在加载账号列表…' : '暂无可展示的账号记录。'}</p> : (
          <div tabIndex={0} role="region" aria-label="账号列表" className="table-wrapper">
            <table className="cms-table users-table">
              <thead><tr><th scope="col">用户名</th><th scope="col">角色</th><th scope="col">权限范围</th><th scope="col">状态</th><th scope="col">最近登录</th><th scope="col">操作</th></tr></thead>
              <tbody>
                {users.map((u) => {
                  const isOwner = u.role === 'owner', isSelf = currentUserId === u.id;
                  const roleBadge = isOwner ? 'cms-badge-info' : u.role === 'admin' ? 'cms-badge-warning' : 'cms-badge-neutral';
                  return (
                    <tr key={u.id}>
                      <th scope="row"><div className="font-semibold">{u.username}</div>{u.display_name && <div className="text-xs font-normal" style={{ color: 'var(--text-secondary)' }}>{u.display_name}</div>}</th>
                      <td><span className={`cms-badge ${roleBadge}`}>{u.role}</span></td>
                      <td><div className="flex max-w-md flex-wrap justify-end gap-1 sm:justify-start">{u.permissions.map((perm) => <span key={perm} className="cms-badge cms-badge-neutral text-[11px]">{PERMISSION_LABELS[perm]}</span>)}</div></td>
                      <td><span className={`cms-badge ${u.is_active ? 'cms-badge-success' : 'cms-badge-danger'}`}>{u.is_active ? '启用中' : '已禁用'}</span></td>
                      <td className="tabular-nums text-xs">{formatDateTime(u.last_login_at)}</td>
                      <td>
                        <div className="flex flex-wrap items-center justify-end gap-1.5 sm:justify-start">
                          <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => { setEditTarget(u); setEditDisplayName(u.display_name ?? ''); setEditRole(u.role === 'owner' ? 'admin' : u.role); setEditPermissions([...u.permissions]); setEditNewPassword(''); setEditError(null); }}>
                            <Edit3 size={13} strokeWidth={1.75} aria-hidden="true" /><span>{isOwner ? '改密/备注' : '编辑/改密'}</span>
                          </button>
                          {!isOwner && !isSelf && (
                            <>
                              <button type="button" className="cms-btn cms-btn-secondary cms-btn-sm" onClick={() => void handleToggleActive(u)}>{u.is_active ? <UserX size={13} strokeWidth={1.75} aria-hidden="true" /> : <UserCheck size={13} strokeWidth={1.75} aria-hidden="true" />}<span>{u.is_active ? '禁用' : '启用'}</span></button>
                              <button type="button" className="cms-btn cms-btn-danger-outline cms-btn-sm" onClick={() => setDeleteTarget(u)}><Trash2 size={13} strokeWidth={1.75} aria-hidden="true" /><span>删除</span></button>
                            </>
                          )}
                          {isOwner && <span className="cms-badge cms-badge-neutral text-[11px]"><Lock size={11} strokeWidth={1.75} aria-hidden="true" /><span>受保护</span></span>}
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

      <ModalSheet
        open={editTarget !== null} title={`编辑账号：${editTarget?.username ?? ''}`} size="wide" lightDismiss={false} busy={savingEdit}
        onClose={() => { if (!savingEdit) setEditTarget(null); }}
        footer={<><button type="button" className="cms-btn cms-btn-secondary min-h-[44px] flex-1 sm:min-h-0 sm:flex-none" disabled={savingEdit} onClick={() => setEditTarget(null)}>取消</button><button type="submit" form={editFormId} className="cms-btn cms-btn-primary min-h-[44px] flex-1 sm:min-h-0 sm:flex-none" disabled={savingEdit}>{savingEdit ? '保存中…' : '保存变更'}</button></>}
      >
        <form id={editFormId} onSubmit={(e) => void handleSaveEdit(e)} className="flex min-w-0 flex-col gap-4 text-sm">
          {editError && <div role="alert" className="flex items-center gap-2 rounded-lg px-3.5 py-2.5 text-xs" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}><AlertCircle size={15} strokeWidth={1.75} className="shrink-0" aria-hidden="true" /><span>{editError}</span></div>}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div className="flex min-w-0 flex-col gap-1.5"><label htmlFor="edit-user-display" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>显示名称</label><input id="edit-user-display" name="display_name" type="text" value={editDisplayName} onChange={(e) => setEditDisplayName(e.target.value)} className="cms-input w-full" /></div>
            <div className="flex min-w-0 flex-col gap-1.5"><label htmlFor="edit-user-new-pw" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>重置密码（留空则保持不变）</label><input id="edit-user-new-pw" name="new_password" type="password" minLength={8} autoComplete="new-password" placeholder="至少 8 位新密码" value={editNewPassword} onChange={(e) => setEditNewPassword(e.target.value)} className="cms-input w-full" /></div>
          </div>
          {editTarget?.role !== 'owner' && (
            <>
              <div className="flex min-w-0 flex-col gap-1.5"><label htmlFor="edit-user-role" className="text-xs font-semibold" style={{ color: 'var(--text-primary)' }}>角色预设</label><select id="edit-user-role" name="role" value={editRole} onChange={(e) => { const next = e.target.value as SubAccountRole; setEditRole(next); setEditPermissions([...ROLE_DEFAULT_PERMISSIONS[next]]); }} className="cms-select w-full">{ROLE_OPTIONS}</select></div>
              <PermissionGrid idPrefix="edit-perm" name="edit_permissions" legend="细粒度权限" selected={editPermissions} colsClass="sm:grid-cols-2" onToggle={(perm) => togglePerm(setEditPermissions, perm)} />
            </>
          )}
        </form>
      </ModalSheet>

      <ConfirmDialog open={deleteTarget !== null} title="确认删除子账号" confirmLabel="确认删除" variant="danger" busy={deleting} onConfirm={() => void handleConfirmDelete()} onClose={() => { if (!deleting) setDeleteTarget(null); }}>
        <p className="m-0">确定要删除子账号 <strong>{deleteTarget?.username}</strong> 吗？该账号的所有在线会话将立即失效。</p>
      </ConfirmDialog>
    </div>
  );
}
