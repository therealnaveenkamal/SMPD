
import sys
import os
import csv
import json
import argparse
import logging
import numpy as np
from datetime import datetime

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.simulator import Simulator

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class ExperimentRunner:
    def __init__(self, output_dir, seed=None):
        self.output_dir = output_dir
        self.results = []
        
        if seed is not None:
            np.random.seed(seed)
            import random
            random.seed(seed)
            logger.info(f"Random seed set to {seed}")
            
        os.makedirs(self.output_dir, exist_ok=True)

    def run_scenario(self, name, scheduler_type, arrival_rate, num_reqs=2000):
        logger.info(f"Starting Scenario: {name} | Scheduler: {scheduler_type} | Rate: {arrival_rate} req/s")
        
        sim = Simulator(scheduler_type=scheduler_type, num_resources=2) # 2x A100
        tasks = sim.generate_workload(num_reqs=num_reqs, arrival_rate=arrival_rate)
        
        start_time = datetime.now()
        completed = sim.run(tasks)
        duration = (datetime.now() - start_time).total_seconds()
        
        logger.info(f"Simulation completed in {duration:.2f}s. Processed {len(completed)} tasks.")
        
        metrics = self._calculate_metrics(name, scheduler_type, tasks, completed)
        self.results.append(metrics)
        return metrics

    def _calculate_metrics(self, name, scheduler, all_tasks, completed_tasks):
        ttfts = []
        itls = []
        
        if not completed_tasks:
            logger.warning(f"No tasks completed for {name}/{scheduler}")
            return {}

        sim_duration = completed_tasks[-1].completion_time - all_tasks[0].arrival_time
        throughput = len(completed_tasks) / sim_duration if sim_duration > 0 else 0

        for t in completed_tasks:
            # TTFT: Start of execution - Arrival
            if t.start_time is not None:
                ttft = t.start_time - t.arrival_time
                ttfts.append(ttft)
            
            # ITL: Inter-Token Latency (Estimated)
            # t.pred_runtime_decode is the total decode time estimated by simulator
            if t.decode_len > 0:
                itl_ms = (t.pred_runtime_decode / t.decode_len) * 1000
                itls.append(itl_ms)
        
        p50_ttft = np.percentile(ttfts, 50) if ttfts else 0
        p95_ttft = np.percentile(ttfts, 95) if ttfts else 0
        p99_ttft = np.percentile(ttfts, 99) if ttfts else 0
        avg_itl = np.mean(itls) if itls else 0
        
        metrics = {
            "scenario": name,
            "scheduler": scheduler,
            "throughput_req_per_sec": throughput,
            "p50_ttft": p50_ttft,
            "p95_ttft": p95_ttft,
            "p99_ttft": p99_ttft,
            "avg_itl_ms": avg_itl,
            "raw_ttft": ttfts # For detailed plotting
        }
        
        logger.info(f"Metrics: p95_ttft={p95_ttft:.4f}s, Throughput={throughput:.2f} r/s")
        return metrics

    def save_results(self):
        metrics_file = os.path.join(self.output_dir, 'metrics.csv')
        raw_file = os.path.join(self.output_dir, 'raw_ttft.json')
        
        # Save CSV Summary
        fieldnames = ["scenario", "scheduler", "throughput_req_per_sec", "p50_ttft", "p95_ttft", "p99_ttft", "avg_itl_ms"]
        
        try:
            with open(metrics_file, 'w') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for r in self.results:
                    # Filter out raw lists for CSV
                    row = {k:v for k,v in r.items() if k in fieldnames}
                    writer.writerow(row)
            logger.info(f"Summary metrics saved to {metrics_file}")
            
            # Save Raw Data JSON
            raw_data = {}
            for r in self.results:
                key = f"{r['scenario']}_{r['scheduler']}"
                raw_data[key] = r.get('raw_ttft', [])
                
            with open(raw_file, 'w') as f:
                json.dump(raw_data, f)
            logger.info(f"Raw distribution data saved to {raw_file}")
            
        except IOError as e:
            logger.error(f"Failed to save results: {e}")

def main():
    parser = argparse.ArgumentParser(description="StableMatch-PD Experiment Runner")
    parser.add_argument('--output-dir', type=str, default='results', help='Directory to save results')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--reqs', type=int, default=2000, help='Number of requests per scenario')
    
    args = parser.parse_args()
    
    runner = ExperimentRunner(args.output_dir, args.seed)
    
    # Define Scenarios
    # Format: (Name, Arrival Rate)
    scenarios = [
        ("Mixed", 15.0),
        ("Burst", 25.0)
    ]
    
    schedulers = ["FIFO", "StableMatch"]
    
    for sc_name, rate in scenarios:
        for sched in schedulers:
            runner.run_scenario(sc_name, sched, rate, num_reqs=args.reqs)
            
    runner.save_results()

if __name__ == "__main__":
    main()
