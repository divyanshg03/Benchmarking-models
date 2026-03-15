import time
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from load_model import load_model
from prompts import PROMPTS

# -------------------------
# Load model
# -------------------------

model, tokenizer = load_model()
model.eval()

device = getattr(model, "device", None)
if device is None:
    device = next(model.parameters()).device

print("Running on device:", device)

# -------------------------
# Warmup (important)
# -------------------------

print("Running warmup...")

for _ in range(2):

    inputs = tokenizer("Warmup prompt", return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        model.generate(**inputs, max_new_tokens=20)

if device.type == "cuda":
    torch.cuda.empty_cache()

print("Warmup complete")

# -------------------------
# Benchmark
# -------------------------

latencies = []
tokens_generated = []

for prompt in PROMPTS:

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            use_cache=True
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    end = time.perf_counter()

    latency = end - start
    latencies.append(latency)

    input_len = int(inputs["input_ids"].shape[-1])
    output_len = int(outputs.shape[-1])

    tokens_generated.append(max(0, output_len - input_len))

# -------------------------
# Metrics
# -------------------------

p50 = float(np.percentile(latencies, 50))
p95 = float(np.percentile(latencies, 95))
p99 = float(np.percentile(latencies, 99))

tokens_per_sec = float(np.sum(tokens_generated) / np.sum(latencies))

gpu_mem = None
if device.type == "cuda":
    gpu_mem = torch.cuda.max_memory_allocated() / 1e9

# -------------------------
# Print Results
# -------------------------

print("\n===== BENCHMARK RESULTS =====")

print(f"p50 latency: {p50:.3f} s")
print(f"p95 latency: {p95:.3f} s")
print(f"p99 latency: {p99:.3f} s")

print(f"tokens/sec: {tokens_per_sec:.2f}")

if gpu_mem is not None:
    print(f"GPU memory used: {gpu_mem:.2f} GB")

# -------------------------
# Save results
# -------------------------

df = pd.DataFrame({
    "latency": latencies,
    "tokens": tokens_generated
})

results_dir = Path("results")
results_dir.mkdir(parents=True, exist_ok=True)

df.to_csv(results_dir / "results.csv", index=False)

summary = pd.DataFrame([{
    "p50_latency": p50,
    "p95_latency": p95,
    "p99_latency": p99,
    "tokens_per_sec": tokens_per_sec,
    "gpu_memory_gb": gpu_mem
}])

summary.to_csv(results_dir / "summary.csv", index=False)

print("\nResults saved to /results")