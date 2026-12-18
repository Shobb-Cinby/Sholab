import { useQuery } from '@tanstack/react-query';
import { adminClient } from '../api/adminClient';
import { queryKeys } from './queryClient';

export function useRuntimesQuery(enabled = true) {
  return useQuery({
    queryKey: queryKeys.runtimes,
    queryFn: () => adminClient.listRuntimes(),
    enabled,
    staleTime: 8_000,
    refetchInterval: 30_000,
    refetchIntervalInBackground: false,
  });
}

export function useQuotaQuery(enabled = true) {
  return useQuery({
    queryKey: queryKeys.quota,
    queryFn: () => adminClient.getQuota(),
    enabled,
    staleTime: 10_000,
    refetchInterval: 30_000,
    refetchIntervalInBackground: false,
  });
}

export function useCatalogQuery(enabled = true) {
  return useQuery({
    queryKey: queryKeys.catalog,
    queryFn: () => adminClient.getCatalog(),
    enabled,
    staleTime: 5 * 60_000,
    refetchOnWindowFocus: false,
  });
}

export function useJobsQuery(enabled = true) {
  return useQuery({
    queryKey: queryKeys.jobs,
    queryFn: () => adminClient.listJobs(),
    enabled,
    staleTime: 10_000,
    refetchInterval: false,
  });
}

export function useTrackerFeedQuery(enabled = true, limit = 150) {
  return useQuery({
    queryKey: queryKeys.trackerFeed(limit),
    queryFn: () => adminClient.getTrackerFeed(limit),
    enabled,
    staleTime: 60_000,
    refetchOnWindowFocus: false,
  });
}

export function useVoicesQuery(enabled = true) {
  return useQuery({
    queryKey: queryKeys.voices(),
    queryFn: () => adminClient.listVoices(),
    enabled,
    staleTime: 10_000,
    refetchOnWindowFocus: false,
  });
}

const TERMINAL_VOICE_JOB_STATUSES = new Set(['succeeded', 'failed', 'canceled']);

export function useVoiceFinetuneJobsQuery(enabled = true) {
  return useQuery({
    queryKey: queryKeys.voiceFinetuneJobs(),
    queryFn: () => adminClient.listVoiceFinetuneJobs({ limit: 50 }),
    enabled,
    staleTime: 6_000,
    refetchInterval: (query) => {
      const list = query.state.data;
      const active = Array.isArray(list)
        && list.some((j) => !TERMINAL_VOICE_JOB_STATUSES.has(j.status));
      return active ? 3_500 : false;
    },
    refetchIntervalInBackground: false,
  });
}

export function useVoiceExtractJobsQuery(enabled = true) {
  return useQuery({
    queryKey: queryKeys.voiceExtractJobs(30),
    queryFn: () => adminClient.listVoiceExtractJobs({ limit: 30 }),
    enabled,
    staleTime: 4_000,
    refetchInterval: (query) => {
      const list = query.state.data;
      const active = Array.isArray(list)
        && list.some((j) => !TERMINAL_VOICE_JOB_STATUSES.has(j.status));
      return active ? 2_500 : false;
    },
    refetchIntervalInBackground: false,
  });
}
