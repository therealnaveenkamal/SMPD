
import numpy as np

class RuntimePredictor:
    def __init__(self):
        # Hardware: NVIDIA A100-80GB
        # Spec: 312 TFLOPS (FP16), 2039 GB/s Bandwidth
        self.flops_peak = 312e12
        self.mem_bw = 1935e9  # GB/s (approx effective)
        
        # Model: LLaMA-2-70B
        # Params: 70e9
        # Layers: 80, Heads: 64, Dim: 8192
        self.params = 70e9
        self.hidden_dim = 8192
        self.layers = 80
        
    def predict_prefill(self, prompt_len):
        """
        Predicts prefill duration (seconds).
        Prefill is typically Compute Bound for batch > 1 or long seq.
        Ops = 2 * P * L
        """
        # Floating point operations included Attention overhead
        # Approx: 2 * Params * Tokens
        total_ops = 2.0 * self.params * prompt_len
        
        # Latency = Ops / Peak_FLOPs
        # Add slight overhead/efficiency factor (e.g. 60% MFU)
        mfu = 0.60
        t_compute = total_ops / (self.flops_peak * mfu)
        
        return t_compute

    def predict_decode(self, output_len):
        """
        Predicts decode duration (seconds) for N tokens.
        Decode is Memory Bound (loading weights every token).
        Time per token = (2 * P) / Bandwidth
        """
        # Bytes to load = 2 bytes * Params (FP16)
        model_size_bytes = 2.0 * self.params
        
        # Time per token
        t_per_token = model_size_bytes / self.mem_bw
        
        # Latency = N * t_per_token
        # Add attention scan overhead (linear in context len) - ignored for simplification
        return output_len * t_per_token

class MemoryPredictor:
    def __init__(self):
        # A100 80GB
        # Model Weights: 70B * 2 bytes = 140GB (Wait, 70B won't fit on 1 A100 80GB for inference without quantization/TP)
        # User said "2x A100". Likely Tensor Parallelism TP=2.
        # So each GPU holds 35B params = 70GB.
        # Wait, 70GB is tight on 80GB.
        # Let's assume LLaMA-13B or 7B for single GPU, OR TP=2 for 70B.
        # Let's verify: "Assume you're using 2XA100".
        # If we run independent instances, we must accept smaller model.
        # If we run TP=2, it's 1 logical resource.
        # Let's assume we are scheduling to "2 Independent Replicas" of a smaller model (e.g. LLaMA-13B) 
        # OR 1 Replica of 70B (TP=2).
        # Proposal says "assigns tasks to GPU resources". Implies multiple workers.
        # Let's assume 2 Replicas of LLaMA-13B (26GB weights). Plenty of space for KV.
        
        self.model_weights_gb = 26.0  # 13B * 2
        
        # KV Cache: 2 * 2 * n_layers * d_model * len * batch
        # 13B: layers=40, dim=5120.
        # Bytes per token (KV) = 2 * 2 * 40 * 5120 * 2 (bytes) / 1e9
        # ~ 1.6 MB per token ??
        # Calculation: 2 (K+V) * n_layers * d_model * sizeof(fp16)
        # = 2 * 40 * 5120 * 2 = 819,200 bytes ~ 0.8 MB per token.
        self.kv_per_token_gb = 0.0008 

    def predict_usage_gb(self, current_tokens):
        return self.model_weights_gb + (current_tokens * self.kv_per_token_gb)
