# Qwen3-8B Inference Benchmark & Serving Lab

Single-GPU vLLM benchmarking and a separate serving experiment for admission control, workload replay and observability.

## Single-GPU benchmark

Qwen3-8B (BF16) served on one NVIDIA A10G (AWS g5.xlarge, 24 GB) using vLLM 0.30.0 as recorded in the original run. The benchmark uses random 512-token inputs, 256-token outputs and one trial per concurrency setting.

![Output throughput and time to first token by concurrency](throughput_vs_ttft.png)

| Max concurrency | Requests | Output tokens/s | Mean TTFT (ms) | P99 TTFT (ms) | Mean TPOT (ms) | P99 ITL (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20 | 28.74 | 150.07 | 150.61 | 34.34 | 35.01 |
| 5 | 50 | 128.64 | 350.10 | 684.97 | 37.63 | 38.07 |
| 20 | 100 | 385.59 | 1224.52 | 2518.70 | 47.19 | 394.43 |
| 40 | 200 | 506.61 | 2849.53 | 9626.13 | 64.41 | 493.98 |

Source: [recorded benchmark summary](bench_summary.txt). TTFT is time to first token; TPOT is time per output token; ITL is inter-token latency. Aggregate output throughput increases 13.4x from concurrency 1 to 20, but P99 TTFT rises substantially. At concurrency 40, the recorded server log reported 98% GPU KV-cache occupancy with three waiting requests.

The recorded startup log reported 22.06 GiB visible GPU memory, a 20.3 GiB engine budget and a 3.16 GiB KV cache (23,040 tokens). A BF16 KV token occupies 144 KiB for 36 layers, eight KV heads and head dimension 128. The theoretical full-length capacity at 8,192 tokens is approximately 2.81 requests; shorter requests can coexist in greater numbers.

The single-user streaming probe recorded roughly 29 content chunks/s and TTFT of 74–264 ms over five repeated prompts. Chunk counts are an approximation, not verified token counts. Warm-up and prefix reuse were not isolated.

## Reproduce

Use a CUDA-compatible Linux environment with Python 3.12 and sufficient GPU memory. Install the recorded engine version if available for your platform; otherwise record the actual version and treat results as a new experiment.

```bash
git clone https://github.com/jureddy9706/Qwen3-8B-with-vLLM.git
cd Qwen3-8B-with-vLLM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install vllm==0.30.0 openai
vllm serve Qwen/Qwen3-8B --max-model-len 8192
```

In another terminal, activate the same environment from the repository root:

```bash
python ttft.py
bash run_benchmarks.sh
python summarize.py | tee results/bench_summary.txt
```

The scripts write new outputs under `results/`, leaving the checked-in summary unchanged.

## Admission-control and observability experiment

The [inference optimization lab](inference-optimization-lab/README.md) implements a Dockerized serving stack with bounded admission, a streaming gateway, Prometheus metrics, workload replay and paired SLO-goodput analysis.

```mermaid
flowchart LR
    R[Replay client] --> V[Direct vLLM endpoint]
    R --> G[Admission gateway]
    G --> V
    G --> M[Prometheus metrics]
    R --> J[Per-request results]
    J --> C[Paired comparison]
```

See [results and validation](inference-optimization-lab/RESULTS.md). CPU tests were reported in the existing lab documentation; GPU gateway speedup and SLO-goodput improvements have not been measured.

## Limitations

- Single GPU, synthetic fixed-length workload, one trial per configuration; different request counts per concurrency.
- Queueing, cache pressure and scheduling effects are not isolated; the data do not establish causality.
- No measured quantization comparison, quality study or real-world cost savings.
- The gateway experiment is distinct from the historical direct-serving benchmark.

Model: [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B). Lab attribution and licensing: [NOTICE](inference-optimization-lab/NOTICE.md), [LICENSE](inference-optimization-lab/LICENSE).
