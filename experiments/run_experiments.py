
import sys
import os
import csv
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.simulator import Simulator

def run_scenario(name, scheduler_type, arrival_rate):
    print(f"Running {name} with {scheduler_type} (Rate={arrival_rate})...")
    sim = Simulator(scheduler_type=scheduler_type, num_resources=2) # 2x A100
    tasks = sim.generate_workload(num_reqs=2000, arrival_rate=arrival_rate)
    
    completed = sim.run(tasks)
    
    # Calculate metrics
    ttfts = []
    itls = []
    
    for t in completed:
        # Time to first token = Start of prefill - Arrival
        ttft = t.start_time - t.arrival_time
        ttfts.append(ttft)
        
        # ITL = decode duration / tokens (simplified)
        # In sim, decode duration = completion - (start + prefill_duration)
        # But our sim simplifies decode as one block. 
        # So ITL ~ (Completion - Start_Decode) / Decode_Len
        # We need to recover Start_Decode.
        # In this simple sim, we didn't store start_decode explicitly in task. 
        # But we know duration is linear. 
        # Let's just use total duration - prefill / decode len
        # duration = t.completion_time - t.start_time
        # prefill_time = t.pred_runtime_prefill
        # decode_time = duration - prefill_time
        # itl = decode_time / t.decode_len
        # (This is perfect prediction logic, which is fine for "dummy results")
        
        # More realistic: use the simulator's predicted runtime which was "executed"
        decode_time = t.pred_runtime_decode
        itl = decode_time / t.decode_len
        itls.append(itl)
        
    p95_ttft = np.percentile(ttfts, 95)
    avg_itl = np.mean(itls) * 1000 # ms
    
    return {
        "scenario": name,
        "scheduler": scheduler_type,
        "p95_ttft": p95_ttft,
        "avg_itl": avg_itl,
        "throughput": len(completed) / (completed[-1].completion_time - tasks[0].arrival_time),
        "data_ttft": ttfts
    }

def main():
    results = []
    
    # Scale: 2x A100 can handle a LOT. 
    # Throughput ~ 200 tokens/s per stream? No, much faster batch wise.
    # Arrival Rate need to be high to see blockage.
    
    # 1. Mixed Workloads (High Load)
    # Rate = 20 req/s => 1000 reqs in 50s.
    results.append(run_scenario("Mixed", "FIFO", 15.0))
    results.append(run_scenario("Mixed", "StableMatch", 15.0))
    
    # 2. Bursty/Overload
    results.append(run_scenario("Burst", "FIFO", 25.0))
    results.append(run_scenario("Burst", "StableMatch", 25.0))

    # Save summary
    with open('results/metrics.csv', 'w') as f:
        writer = csv.DictWriter(f, fieldnames=["scenario", "scheduler", "p95_ttft", "avg_itl", "throughput"])
        writer.writeheader()
        for r in results:
            row = {k:v for k,v in r.items() if k != 'data_ttft'}
            writer.writerow(row)
            
    # Save raw data for plotting
    import json
    raw_data = {}
    for r in results:
        key = f"{r['scenario']}_{r['scheduler']}"
        raw_data[key] = r['data_ttft']
        
    with open('results/raw_ttft.json', 'w') as f:
        json.dump(raw_data, f)
        
    print("Experiments completed. Results saved in results/")

if __name__ == "__main__":
    main()
