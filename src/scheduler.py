
import collections

class StableMatchScheduler:
    def __init__(self, alpha=1.0, beta=1.0, gamma=1.0, delta=1.0, kappa=1.0):
        # Tuning knobs for preference formulas
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.kappa = kappa

    def schedule(self, current_time, pending_tasks, resources):
        """
        Runs windowed Gale-Shapley to assign prefill and decode tasks to resources.
        Returns a dictionary: {resource_id: [assigned_tasks]}
        """
        # separate tasks into prefill and decode (in full system)
        # For simulation, we treat them as tasks competing for resources.
        # Ideally, we split resources into prefill-capable and decode-capable if simplified,
        # but proposal says "disaggregated" so we might map tasks to specific pipeline types.
        
        # Let's run GS for the whole pool for simplicity, or split.
        # Proposal: "runs Gale–Shapley ... separately for prefill and decode pools"
        
        prefill_tasks = [t for t in pending_tasks if t.is_prefill]
        decode_tasks = [t for t in pending_tasks if not t.is_prefill]
        
        allocations = {r.id: [] for r in resources}
        
        # 1. Schedule Prefill
        if prefill_tasks:
            self._run_gale_shapley(prefill_tasks, resources, allocations, current_time)
            
        # 2. Schedule Decode
        # (Decoding might need same or different resources depending on setup. 
        # Assuming unified pool but constrained capacities).
        if decode_tasks:
            self._run_gale_shapley(decode_tasks, resources, allocations, current_time)
            
        return allocations

    def _run_gale_shapley(self, tasks, resources, allocations, current_time):
        # Residents = Tasks, Hospitals = Resources
        
        # 1. Compute Preferences
        # Task preferences over resources
        task_prefs = {}
        for t in tasks:
            ranked_resources = sorted(resources, key=lambda r: self._calc_task_score(t, r, current_time), reverse=True)
            task_prefs[t.id] = [r.id for r in ranked_resources]
            
        # Resource preferences over tasks
        resource_prefs = {}
        for r in resources:
            ranked_tasks = sorted(tasks, key=lambda t: self._calc_resource_score(r, t), reverse=True)
            # Store as map for O(1) checking
            resource_prefs[r.id] = {t.id: i for i, t in enumerate(ranked_tasks)}

        # 2. Gale-Shapley (Residents/Tasks Proposing)
        free_tasks = collections.deque(tasks)
        task_proposals_count = {t.id: 0 for t in tasks} # index of next resource to propose to
        
        # Track current matching manually to respect capacities
        # resource_matches[r_id] = [(task_id, rank_score_for_resource)]
        resource_matches = {r.id: [] for r in resources}
        # Pre-fill with already assigned (if any, from previous phase) - skipped for now
        
        while free_tasks:
            task = free_tasks[0]
            
            # If task has proposed to everyone, drop it (wait for next window)
            if task_proposals_count[task.id] >= len(resources):
                free_tasks.popleft()
                continue
                
            # Get next preferred resource
            r_id = task_prefs[task.id][task_proposals_count[task.id]]
            task_proposals_count[task.id] += 1
            
            resource = next(r for r in resources if r.id == r_id)
            
            # Check capacity
            current_count = len(resource_matches[r_id]) + len(allocations[r_id]) # include pre-allocation
            
            if current_count < resource.max_slots:
                # Room available, tentatively accept
                resource_matches[r_id].append(task)
                free_tasks.popleft()
            else:
                # Resource full, check if this task is better than worst current resident
                # We need to compare against tasks in `resource_matches[r_id]` only.
                # Find worst task
                current_residents = resource_matches[r_id]
                # Pref map: lower index is better
                resident_ranks = [(t, resource_prefs[r.id].get(t.id, 9999)) for t in current_residents]
                worst_task, worst_rank = max(resident_ranks, key=lambda x: x[1])
                
                new_rank = resource_prefs[r.id].get(task.id, 9999)
                
                if new_rank < worst_rank:
                    # Swap
                    resource_matches[r_id].remove(worst_task)
                    resource_matches[r_id].append(task)
                    free_tasks.popleft()
                    free_tasks.append(worst_task) # Worst task becomes free
                else:
                    # Rejected
                    pass 
        
        # Commit matches to allocations
        for r_id, assigned in resource_matches.items():
            allocations[r_id].extend(assigned)

    def _calc_task_score(self, task, resource, current_time):
        # pref_t(r) score (High is good)
        # Using simplified heuristic based on proposal
        # pref_t(r) ~ - (start_time + runtime) + ...
        
        # We want to minimize completion time, so Score = -PredictedEndTime
        estimated_wait = max(0, resource.available_time - current_time)
        pred_runtime = task.pred_runtime
        
        score = - (estimated_wait + pred_runtime)
        
        # Add affinity logic (alpha/beta)
        # Frag: penalize if resource is fragmented (simulated by random or load)
        frag_penalty = 0.1 * len(resource.current_tasks)
        score -= self.alpha * frag_penalty
        
        return score

    def _calc_resource_score(self, resource, task):
        # pref_r(t)
        # resource wants to smooth utilization and max cache hit
        
        # dummy cache hit score
        cache_hit = 1.0 if (task.group_id and task.group_id == resource.last_group_id) else 0.0
        
        score = self.delta * cache_hit
        return score
