import { useJobsQuery } from '../app/useStudioQueries';
import { useWorkspaceUI } from '../app/WorkspaceUIContext';
import { RunsCenter } from '../features/runs/RunsCenter';

export default function RunsPage() {
  const { adminMe, hasPerm } = useWorkspaceUI();
  const canReadFleet = hasPerm('fleet:read');
  const canReadWorkflows = hasPerm('playground:use');
  const { data: jobs = [], isFetching, refetch } = useJobsQuery(canReadFleet);
  const isViewer = adminMe.role === 'viewer';
  const canCancelJobs = hasPerm('fleet:stop') && !isViewer;
  const canCancelWorkflows = canReadWorkflows && !isViewer;

  return (
    <RunsCenter
      jobs={jobs}
      jobsLoading={isFetching}
      canReadFleet={canReadFleet}
      canReadWorkflows={canReadWorkflows}
      canCancelJobs={canCancelJobs}
      canCancelWorkflows={canCancelWorkflows}
      onRefreshJobs={async () => { await refetch(); }}
    />
  );
}
