import { QueryClient } from '@tanstack/react-query';
import { AdminApiError } from '../api/adminClient';

export const studioQueryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 15_000,
      gcTime: 5 * 60_000,
      refetchOnWindowFocus: true,
      refetchOnReconnect: true,
      retry: (failureCount, error) => {
        if (error instanceof AdminApiError && (error.status === 401 || error.status === 403 || error.status === 404)) {
          return false;
        }
        return failureCount < 1;
      },
    },
  },
});

export const queryKeys = {
  authMe: ['auth', 'me'] as const,
  runtimes: ['fleet', 'runtimes'] as const,
  quota: ['fleet', 'quota'] as const,
  orphans: ['fleet', 'orphans'] as const,
  catalog: ['catalog', 'all'] as const,
  jobs: ['runs', 'jobs'] as const,
  workflows: (includeHidden = false) => ['workflows', 'list', { includeHidden }] as const,
  workflowRuns: (workflowId?: string) => ['workflows', 'runs', workflowId ?? 'all'] as const,
  assets: (params?: Record<string, unknown>) => ['assets', 'list', params ?? {}] as const,
  trackerFeed: (limit = 150) => ['models', 'trackerFeed', limit] as const,
  notebooks: ['notebooks', 'list'] as const,
  voices: (params?: Record<string, unknown>) => ['voices', 'catalog', params ?? {}] as const,
  voiceFinetuneJobs: (voiceId?: string) => ['voices', 'finetune', voiceId ?? 'all'] as const,
  voiceExtractJobs: (limit = 30) => ['voices', 'extract', limit] as const,
};
