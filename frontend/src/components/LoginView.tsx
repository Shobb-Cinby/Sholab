import { useState, type FormEvent } from 'react';
import { AlertCircle, Cpu, Eye, EyeOff, LogIn, Moon, Play, ShieldCheck, Sun } from 'lucide-react';
import { adminClient, AdminApiError } from '../api/adminClient';
import type { ThemeMode } from '../hooks/useTheme';
import type { AdminMeDTO } from '../types/api';

export interface LoginViewProps {
  theme: ThemeMode;
  onToggleTheme: () => void;
  onLoginSuccess: (me: AdminMeDTO) => void;
}

const CAPABILITIES = [
  { icon: Cpu, title: '解耦算力池与弹性调度', description: 'L4 常驻 LLM 推理池与弹性 ComfyUI 池分离，内置 Least-Busy 并发均衡、自动抢卡重试与止损熔断。' },
  { icon: Play, title: '全模态工作流与交互演练', description: '两层工作流画布、笔记本在线调试台、持久资产库与多模态 LLM / 图像 / 视频 / TTS 演练。' },
  { icon: ShieldCheck, title: '模型追踪与多租户治理', description: '每日模型追踪自动同步、OpenAI 兼容外放网关、密钥保险箱与细粒度 RBAC 权限矩阵。' },
] as const;

function BrandLockup() {
  return (
    <div className="flex items-center gap-3">
      <span
        className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-xl"
        style={{ backgroundColor: 'var(--text-primary)', color: 'var(--bg-surface)' }}
        aria-hidden="true"
      >
        <svg width={20} height={20} viewBox="0 0 24 24" fill="none">
          <rect x="3" y="3" width="7.5" height="7.5" rx="2" fill="currentColor" />
          <rect x="13.5" y="3" width="7.5" height="7.5" rx="2" fill="var(--accent)" />
          <rect x="3" y="13.5" width="7.5" height="7.5" rx="2" fill="currentColor" fillOpacity="0.45" />
          <rect x="13.5" y="13.5" width="7.5" height="7.5" rx="2" fill="currentColor" />
        </svg>
      </span>
      <div>
        <div className="font-display text-base font-bold tracking-tight" style={{ color: 'var(--text-primary)' }}>Colab Model Studio</div>
        <div className="text-xs" style={{ color: 'var(--text-muted)' }}>GPU 算力集群与多模态工作台</div>
      </div>
    </div>
  );
}

export function LoginView({ theme, onToggleTheme, onLoginSuccess }: LoginViewProps) {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [showPw, setShowPw] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (submitting) return;
    setErrorMsg(null);
    setSubmitting(true);
    try {
      onLoginSuccess(await adminClient.login({ username: username.trim(), password }));
    } catch (err) {
      if (err instanceof AdminApiError && err.status === 429) {
        const retryNote = err.retryAfterSec !== null ? `（请等待 ${err.retryAfterSec} 秒后重试）` : '';
        setErrorMsg(`登录尝试过于频繁，请稍后再试${retryNote}`);
      } else {
        setErrorMsg(err instanceof Error && err.message ? err.message : '登录失败，请检查账号或密码。');
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="relative flex min-h-dvh w-full flex-col lg:grid lg:grid-cols-12" style={{ backgroundColor: 'var(--bg-canvas)', color: 'var(--text-primary)' }}>
      <div className="absolute top-4 right-4 z-10 sm:top-6 sm:right-6">
        <button type="button" className="cms-btn cms-btn-secondary" onClick={onToggleTheme} aria-label={theme === 'dark' ? '切换为浅色模式' : '切换为深色模式'}>
          {theme === 'dark' ? <Sun size={16} strokeWidth={1.75} aria-hidden="true" /> : <Moon size={16} strokeWidth={1.75} aria-hidden="true" />}
          <span className="hidden sm:inline">{theme === 'dark' ? '浅色模式' : '深色模式'}</span>
        </button>
      </div>

      <aside aria-label="平台简介" className="hidden lg:col-span-6 lg:flex lg:flex-col lg:justify-between lg:p-12 xl:col-span-7 xl:p-16" style={{ backgroundColor: 'var(--bg-rail)', borderInlineEnd: '1px solid var(--border-subtle)' }}>
        <BrandLockup />
        <div className="my-auto max-w-xl py-10">
          <h2 className="m-0 font-display text-3xl font-bold leading-snug tracking-tight" style={{ color: 'var(--text-primary)' }}>
            统一调度 Colab GPU 算力与多模态模型服务
          </h2>
          <p className="mt-4 mb-8 text-[15px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
            面向开发与运维团队的算力工作台，集中掌控 GPU 实例生命周期、实时遥测燃耗与 OpenAI 兼容网关。
          </p>
          <ul className="m-0 flex list-none flex-col gap-5 p-0">
            {CAPABILITIES.map(({ icon: Icon, title, description }) => (
              <li key={title} className="flex items-start gap-3.5">
                <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-lg" style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)', color: 'var(--accent-soft-text)', boxShadow: 'var(--shadow-card)' }}>
                  <Icon size={18} strokeWidth={1.75} aria-hidden="true" />
                </div>
                <div className="min-w-0">
                  <div className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>{title}</div>
                  <p className="m-0 mt-1 text-xs leading-relaxed" style={{ color: 'var(--text-secondary)' }}>{description}</p>
                </div>
              </li>
            ))}
          </ul>
        </div>
        <div className="text-xs" style={{ color: 'var(--text-muted)' }}>Colab Model Studio · Operate Mode Workstation</div>
      </aside>

      <div className="flex flex-1 flex-col items-center justify-center px-4 py-16 sm:px-8 lg:col-span-6 xl:col-span-5">
        <main className="cms-tray w-full max-w-[440px]">
          <div className="cms-tray-inner p-6 sm:p-7">
            <div className="mb-6 lg:hidden"><BrandLockup /></div>
            <div className="mb-6">
              <h1 className="m-0 font-display text-xl font-bold tracking-tight" style={{ color: 'var(--text-primary)' }}>管理员控制面板登录</h1>
              <p className="m-0 mt-1.5 text-sm" style={{ color: 'var(--text-secondary)' }}>使用管理员或操作员账号登录以管理集群与网关</p>
            </div>

            {errorMsg && (
              <div role="alert" className="mb-5 flex items-start gap-2.5 rounded-lg px-3.5 py-3 text-sm" style={{ backgroundColor: 'var(--danger-bg)', color: 'var(--danger-text)', border: '1px solid var(--danger-border)' }}>
                <AlertCircle size={18} strokeWidth={1.75} className="mt-0.5 shrink-0" aria-hidden="true" />
                <span>{errorMsg}</span>
              </div>
            )}

            <form onSubmit={(e) => void handleSubmit(e)} className="flex flex-col gap-5">
              <div className="flex flex-col gap-1.5">
                <label htmlFor="login-username" className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>管理员账号</label>
                <input id="login-username" name="username" type="text" className="cms-input" autoComplete="username" autoCorrect="off" autoCapitalize="none" spellCheck={false} required value={username} onChange={(e) => setUsername(e.target.value)} disabled={submitting} placeholder="请输入管理员账号" />
              </div>
              <div className="flex flex-col gap-1.5">
                <label htmlFor="login-password" className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>管理员密码</label>
                <div className="relative flex items-center">
                  <input id="login-password" name="password" type={showPw ? 'text' : 'password'} className="cms-input pe-12" autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} disabled={submitting} placeholder="请输入管理员密码" />
                  <button type="button" className="cms-btn cms-btn-ghost cms-btn-sm absolute end-1" aria-pressed={showPw} aria-label={showPw ? '隐藏密码' : '显示密码'} onClick={() => setShowPw((prev) => !prev)} disabled={submitting}>
                    {showPw ? <EyeOff size={16} strokeWidth={1.75} aria-hidden="true" /> : <Eye size={16} strokeWidth={1.75} aria-hidden="true" />}
                  </button>
                </div>
              </div>
              <button type="submit" className="cms-btn cms-btn-primary mt-1 min-h-[44px] w-full" disabled={submitting}>
                <LogIn size={16} strokeWidth={1.75} aria-hidden="true" />
                <span>{submitting ? '正在登录…' : '登录控制面板'}</span>
              </button>
            </form>
          </div>
          <div className="cms-tray-footer">
            <span>Concentric Warm-Gray &amp; Cobalt</span>
            <span className="font-mono-data">v2.0</span>
          </div>
        </main>
      </div>
    </div>
  );
}
