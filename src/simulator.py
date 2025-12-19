
import random
import numpy as np
import heapq
from src.scheduler import StableMatchScheduler
from src.predictors import RuntimePredictor, MemoryPredictor

class Task:
    def __init__(self, tid, arrival_time, prompt_len, decode_len, group_id=None):
        self.id = tid
        self.arrival_time = arrival_time
        self.prompt_len = prompt_len
        self.decode_len = decode_len
        self.group_id = group_id
        
        self.is_prefill = True
        self.start_time = None
        self.completion_time = None
        self.pred_runtime = 0
        
        # Metrics
        self.ttft = 0
        
    def __repr__(self):
        return f"T{self.id}(A={self.arrival_time:.2f})"

class Resource:
    def __init__(self, rid, total_hbm_gb=80.0):
        self.id = rid
        self.total_hbm = total_hbm_gb
        self.used_hbm = 26.0 # Weights
        
        # Slots (Max concurrent reqs) - A100 is powerful, but let's soft-limit to see queueing
        self.max_slots = 64 
        self.current_tasks = [] 
        
        self.available_time = 0.0 # When it becomes free (simple model)
        # Actually in continuous batching, it's always "available" up to capacity
        # For this Sim, we use "Slot Availability" time approach or simpler "Load" approach
        
        self.finish_times = [] # Heap of finish times of current tasks

    def can_accommodate(self, task, mem_predictor):
        if len(self.current_tasks) >= self.max_slots:
            return False
            
        # Check HBM
        # Estimate task memory: KV cache for (prompt + decode) max length
        # Using peak usage approximation
        required_kv = mem_predictor.kv_per_token_gb * (task.prompt_len + task.decode_len)
        if self.used_hbm + required_kv > self.total_hbm:
            return False
        return True
        
    def allocate(self, task, mem_predictor):
        required_kv = mem_predictor.kv_per_token_gb * (task.prompt_len + task.decode_len)
        self.used_hbm += required_kv
        self.current_tasks.append(task)
    
    def release(self, task, mem_predictor):
        required_kv = mem_predictor.kv_per_token_gb * (task.prompt_len + task.decode_len)
        self.used_hbm -= required_kv
        if task in self.current_tasks:
            self.current_tasks.remove(task)

class Simulator:
    def __init__(self, num_resources=2, scheduler_type='StableMatch'):
        self.time = 0.0
        # 2x A100-80GB
        self.resources = [Resource(i, total_hbm_gb=80.0) for i in range(num_resources)]
        
        if scheduler_type == 'StableMatch':
            self.scheduler = StableMatchScheduler()
        else:
            self.scheduler = None
            
        self.runtime_predictor = RuntimePredictor()
        self.mem_predictor = MemoryPredictor()
        self.completed_tasks = []
        
    def generate_workload(self, num_reqs=1000, arrival_rate=10.0):
        # High arrival rate to saturate 2 GPUs
        tasks = []
        t = 0.0
        for i in range(num_reqs):
            t += random.expovariate(arrival_rate)
            # ShareGPT-like distribution: Lognormal or Gamma
            # Prompt: Mean 500, Long tail
            plen = int(np.random.gamma(shape=2.0, scale=250.0)) # Mean 500
            plen = max(10, min(plen, 4096))
            
            # Decode: Mean 150
            dlen = int(np.random.gamma(shape=2.0, scale=75.0)) # Mean 150
            dlen = max(10, min(dlen, 2048))
            
            tasks.append(Task(i, t, plen, dlen))
        return tasks

    def run(self, tasks):
        # Event structure: (time, type, priority, task, resource_id)
        # types: 0=ARRIVAL, 1=COMPLETION
        events = []
        for t in tasks:
            heapq.heappush(events, (t.arrival_time, 0, t.id, t, None))
            
        ready_queue = []
        
        current_time = 0.0
        
        while events:
            evt_time, evt_type, _, task, r_id = heapq.heappop(events)
            current_time = evt_time
            
            if evt_type == 0: # ARRIVAL
                # Predict runtimes
                task.pred_runtime_prefill = self.runtime_predictor.predict_prefill(task.prompt_len)
                task.pred_runtime_decode = self.runtime_predictor.predict_decode(task.decode_len)
                task.pred_runtime = task.pred_runtime_prefill
                
                ready_queue.append(task)
                
            elif evt_type == 1: # COMPLETION
                resource = self.resources[r_id]
                
                if task.is_prefill:
                    # Switch to Decode
                    task.is_prefill = False
                    task.pred_runtime = task.pred_runtime_decode
                    task.ttft = current_time - task.arrival_time # Record TTFT
                    
                    # For disaggregated, we might reschedule or keep on same.
                    # Simplified: Keep on same resource for decode (Unified Worker)
                    # Update finish time
                    finish_time = current_time + task.pred_runtime
                    heapq.heappush(events, (finish_time, 1, task.id, task, r_id))
                    
                else:
                    # Finished Decode
                    task.completion_time = current_time
                    self.completed_tasks.append(task)
                    resource.release(task, self.mem_predictor)

            # TRY SCHEDULE
            # Attempt to schedule waiting tasks
            # 1. Update Resource State (implicitly done by release)
            # 2. Call Scheduler
            
            if ready_queue:
                # Identify valid resources
                # In FIFO, we take head of queue.
                # In StableMatch, we look at all ready tasks.
                
                if self.scheduler:
                    # StableMatch logic
                    # We pass the WHOLE ready queue to matching
                    allocations = self.scheduler.schedule(current_time, ready_queue, self.resources)
                    
                    for r_id_alloc, assigned in allocations.items():
                        res = self.resources[r_id_alloc]
                        for t in assigned:
                            # Re-verify capacity (GS handles it, but double check)
                            if res.can_accommodate(t, self.mem_predictor):
                                if t in ready_queue:
                                    ready_queue.remove(t)
                                    res.allocate(t, self.mem_predictor)
                                    
                                    if t.start_time is None: t.start_time = current_time
                                    
                                    duration = t.pred_runtime
                                    finish_time = current_time + duration
                                    heapq.heappush(events, (finish_time, 1, t.id, t, res.id))

                else:
                    # FIFO logic
                    # Greedily assign to first available resource
                    # Sort by arrival (implicit in list order usually)
                    # But ready_queue might be mixed if we only pop from head
                    
                    # Try to schedule head
                    while ready_queue:
                        cand_task = ready_queue[0]
                        assigned = False
                        
                        # Try all resources
                        # Simple load balancing: pick least loaded? Or first fit?
                        # FIFO typically First Fit or Round Robin
                        candidates = sorted(self.resources, key=lambda r: len(r.current_tasks))
                        
                        for res in candidates:
                            if res.can_accommodate(cand_task, self.mem_predictor):
                                ready_queue.pop(0)
                                res.allocate(cand_task, self.mem_predictor)
                                
                                if cand_task.start_time is None: cand_task.start_time = current_time
                                
                                duration = cand_task.pred_runtime
                                finish_time = current_time + duration
                                heapq.heappush(events, (finish_time, 1, cand_task.id, cand_task, res.id))
                                assigned = True
                                break
                        
                        if not assigned:
                            # HoL Blocking: If head cannot run, NO ONE runs (strict FIFO)
                            # Or we can do backfilling? 
                            # Strict FIFO is the baseline to beat.
                            break

        return self.completed_tasks
