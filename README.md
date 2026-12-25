# LLM Inference Engineering Roadmap

**Live site:** [https://praveen7512.github.io/llm-inference-engineering-roadmap/](https://praveen7512.github.io/llm-inference-engineering-roadmap/)

**KV Cache checklist:** [Videos & Reading Checklist](#kv-cache--videos--reading-checklist)

End-to-end 6-stage, 12-week weekend roadmap. Har weekend 3 timed blocks: **30 min Read**, **40 min Hands-on Lab**, **25 min 5-line Summary + Bottleneck Note**.

Android engineer + DL foundation ke liye banaya gaya hai. Compute sasta rakho: **Mac CPU + free Google Colab T4** Stages 1–5 ke liye. RunPod/Lambda sirf Stage 6 mein optional.

![6-stage weekend roadmap](assets/llm_inference_engineering_roadmap.png)

![Inference physics: prefill vs decode](assets/inference_physics_visual.png)

## Aaj ka pehla block (30–40 min)

Sirf ye karo:

```bash
python3 labs/stage1_kv_cache_calc.py
```

Script 7B (MHA) aur 8B (GQA) ke weights + KV cache ko sequence length aur batch size ke across print karta hai, FP16 vs FP8.

Phir [Kipply: Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) kholo aur sirf **prefill vs decode** aur **KV cache** wala hissa padho.

## Study method (har weekend)

| Block | Time | Kaam |
| --- | --- | --- |
| Block 1 | 30 min | Ek concept padho. Rough notes. |
| Block 2 | 40 min | Chhota hands-on lab ya benchmark. CPU / Colab T4. |
| Block 3 | 25 min | Apne words mein 5-line summary + bottleneck note. |

Rule: ek block, ek kaam. Block khatam, checkbox tick, phone side.

## 12-week plan

### Stage 1 — Inference Physics & Math (Week 1–2)

Prefill compute-bound hota hai. Decode memory-bound hota hai. TTFT prefill se, TPOT decode se.

#### Week 1 — Prefill vs Decode

- [ ] **Block 1 · 30 min · Read:** [Kipply blog](https://kipp.ly/transformer-inference-arithmetic/) se prefill vs decode. Note: kaunsa phase compute-bound hai, kaunsa memory-bound.
- [ ] **Block 2 · 40 min · Lab:** `python3 labs/stage1_kv_cache_calc.py`. Dekho weights fixed hain, KV cache seq aur batch ke saath badhta hai.
- [ ] **Block 3 · 25 min · Summary:** 5 lines. Bottleneck likho: decode mein GPU math wait kyun karta hai.

#### Week 2 — Metrics, KV formula, Roofline

- [ ] **Block 1 · 30 min · Read:** TTFT, TPOT, throughput. [Modal Roofline](https://modal.com/gpu-glossary/perf/roofline-model). [Baseten book](https://www.baseten.co/inference-engineering/book/) ke early chapters.
- [ ] **Block 2 · 40 min · Lab:** Calculator output se chhoti table: batch 1 vs 8, seq 512 vs 8192. Decode intensity batch=1 pe estimate karo.
- [ ] **Block 3 · 25 min · Summary:** 5 lines. Bottleneck: arithmetic intensity kam ho to memory roof pehle hit hoti hai.

### Stage 2 — KV Cache & Attention (Week 3–4)

#### Week 3 — MHA vs MQA vs GQA vs MLA

- [ ] **Block 1 · 30 min · Read:** KV heads kam karne se cache kaise chhota hota hai. MHA, MQA, GQA, MLA ka farq.
- [ ] **Block 2 · 40 min · Lab:** Script ka **MHA vs GQA** section dekho. Same shape pe GQA cache 4x chhota hai (32 KV heads vs 8).
- [ ] **Block 3 · 25 min · Summary:** 5 lines. Bottleneck: long context pe KV cache, weights nahi, memory kha sakta hai.

#### Week 4 — PagedAttention, prefix cache, FlashAttention

- [ ] **Block 1 · 30 min · Read:** [vLLM PagedAttention blog](https://vllm.ai/blog/2023-06-20-vllm), [PagedAttention paper](https://arxiv.org/abs/2309.06180), [FlashAttention paper](https://arxiv.org/abs/2205.14135) ka intro.
- [ ] **Block 2 · 40 min · Lab:** CPU pe socho/likho: contiguous KV allocation mein fragmentation vs fixed-size blocks. FlashAttention ka point: HBM trips kam, SRAM tiling.
- [ ] **Block 3 · 25 min · Summary:** 5 lines. Bottleneck: KV memory waste vs attention IO.

> KV cache ke videos + reading links: [KV Cache — Videos & Reading Checklist](#kv-cache--videos--reading-checklist)

## KV Cache — Videos & Reading Checklist

KV cache ke saare videos, blog, book chapter aur papers ek jagah, study order mein. Live site pe bhi yahi checklist hai: [KV Cache Checklist](https://praveen7512.github.io/llm-inference-engineering-roadmap/#kv-cache).

### Step 1 — Visual Intuition (Videos)

- [ ] **Video:** [Vizuara — Key Value Cache from Scratch (59 min)](https://www.youtube.com/watch?v=IDwTiS4_bKo)
- [ ] **Video:** [The KV Cache: Why LLMs Store Keys and Values — Lecture 11 (35 min)](https://www.youtube.com/watch?v=-rQT4AaZXKI)

### Step 2 — Hands-On Code (Blog)

- [ ] **Blog:** [KV Cache from scratch in nanoVLM (Hugging Face Blog)](https://huggingface.co/blog/kv-cache)

### Step 3 — Production Serving & Prefix Caching (Book Chapter)

- [ ] **Book:** [Inference Engineering Ch 5.3 — Caching (Philip Kiely, Baseten)](https://www.baseten.co/inference-engineering/book/05-techniques/5.3-caching.md)

### Step 4 — Deep-Dive Papers

- [ ] **Paper:** [vLLM PagedAttention Paper (arXiv:2309.06180)](https://arxiv.org/abs/2309.06180)
- [ ] **Paper:** [Noam Shazeer — Fast Transformer Decoding (arXiv:1911.02150)](https://arxiv.org/abs/1911.02150)

### Step 5 — Interview & 2026 Latest Updates (Bonus Videos)

- [ ] **Video:** [The LLM Interview Series #1: What exactly is the KV Cache? (48 min)](https://www.youtube.com/watch?v=CxRGWfcGVbs)
- [ ] **Video:** [What's New in Inference Engineering — Philip Kiely (19 min)](https://www.youtube.com/watch?v=75ckHC2LU_0)

### Stage 3 — Quantization (Week 5–6)

#### Week 5 — FP16 / BF16 → FP8 / INT8 / INT4

- [ ] **Block 1 · 30 min · Read:** [ML@Scale memory optimizations](https://www.machinelearningatscale.com/llm-inference-at-scale/inference-memory-optimizations/). Weight quantization vs KV cache quantization.
- [ ] **Block 2 · 40 min · Lab:** Calculator ke FP16 vs FP8 columns compare karo. Weights aur KV dono half ho jaate hain jab 2 bytes se 1 byte.
- [ ] **Block 3 · 25 min · Summary:** 5 lines. Bottleneck: decode memory-bound hai, isliye chhote weights decode ko tez karte hain.

#### Week 6 — AWQ, GPTQ, SmoothQuant, GGUF

- [ ] **Block 1 · 30 min · Read:** Outliers problem. AWQ vs GPTQ vs SmoothQuant, ek line mein farq.
- [ ] **Block 2 · 40 min · Lab:** Mac CPU pe llama.cpp + chhota GGUF model. Tokens/sec note karo. Bada 7B download optional, pehle 1B class model.
- [ ] **Block 3 · 25 min · Summary:** 5 lines. Bottleneck: quality drop vs speed gain.

### Stage 4 — Serving Engines & Batching (Week 7–8)

#### Week 7 — Static vs continuous batching

- [ ] **Block 1 · 30 min · Read:** Static batching vs continuous (iteration-level) batching. Chunked prefill.
- [ ] **Block 2 · 40 min · Lab:** Python mein chhoti request queue simulate karo: static batch tab tak wait karta hai jab tak sab requests khatam na hon. Continuous batch finished request ki jagah nayi daalta hai.
- [ ] **Block 3 · 25 min · Summary:** 5 lines. Bottleneck: static batching mein GPU idle slots.

#### Week 8 — vLLM / SGLang aur load test

- [ ] **Block 1 · 30 min · Read:** vLLM, SGLang (RadixAttention), TensorRT-LLM — kab kaunsa. Concurrency vs latency.
- [ ] **Block 2 · 40 min · Lab:** Free Colab T4 pe chhota model (0.5B–1B). Generate time measure karo: TTFT aur tokens/sec. vLLM T4 pe tight ho sakta hai, transformers fallback theek hai.
- [ ] **Block 3 · 25 min · Summary:** 5 lines. Bottleneck: concurrency badhne pe latency kahan toot-ti hai.

### Stage 5 — Faster Decoding & GPU Kernels (Week 9–10)

#### Week 9 — Speculative decoding

- [ ] **Block 1 · 30 min · Read:** Draft model chhote steps propose karta hai, target model verify karta hai. Lossless, jab acceptance sahi ho.
- [ ] **Block 2 · 40 min · Lab:** CPU pe toy loop: draft 4 tokens propose kare, verify kitne accept hue. Acceptance rate vs speedup socho.
- [ ] **Block 3 · 25 min · Summary:** 5 lines. Bottleneck: draft galat ho to extra verify kaam waste.

#### Week 10 — GPU basics, Triton, profiling

- [ ] **Block 1 · 30 min · Read:** [CUDA programming model](https://modal.com/gpu-glossary/device-software/cuda-programming-model), [Tensor Core](https://modal.com/gpu-glossary/device-hardware/tensor-core). SM, warp, HBM, SRAM.
- [ ] **Block 2 · 40 min · Lab:** [TensorTonic LLM Optimization Handbook](https://github.com/TensorTonic/llm-optimization-handbook) se ek chhota kernel/problem. Colab T4 pe `torch.profiler` se ek forward pass dekho.
- [ ] **Block 3 · 25 min · Summary:** 5 lines. Bottleneck: kernel memory-bound hai ya compute-bound.

### Stage 6 — Scale & Production (Week 11–12)

Compute: pehle Colab T4 + chhota model. Optional rented GPU sirf capstone ke liye. Rough cost: chhota inference GPU aksar ~$0.40–$1.50/hour, A100 class ~$1.50–$3/hour. 2–3 ghante ≈ kuch dollars. Rent karne se pehle current price check karo.

#### Week 11 — Parallelism aur disaggregation

- [ ] **Block 1 · 30 min · Read:** Tensor Parallelism vs Pipeline Parallelism. Disaggregated prefill/decode. KV-aware routing.
- [ ] **Block 2 · 40 min · Lab:** Paper/diagram pe ek request ka path draw karo: prefill worker, decode worker, KV transfer. Cost-per-token ka simple formula likho.
- [ ] **Block 3 · 25 min · Summary:** 5 lines. Bottleneck: multi-GPU pe communication, ya prefill/decode imbalance.

#### Week 12 — Capstone

- [ ] **Block 1 · 30 min · Read:** [RitOnchain LLM Inference Engineering](https://github.com/RitOnchain/llm-inference-engineering) se production serving checklist. [Fanout roadmap](https://fanout.sh/blog/llm-inference-engineer-roadmap) se gaps check.
- [ ] **Block 2 · 40 min · Lab:** 7B/8B serve + benchmark, ya T4 pe chhota model agar 7B fit na ho. Record: TTFT, TPOT, throughput, memory.
- [ ] **Block 3 · 25 min · Summary:** Poore 12 weeks ka bottleneck note. Agle experiment ka ek next step.

**YAAD RAKHO:** Pehle Stage 1–4 master karo (math + KV cache + quantization + serving).

## Quick Math Cheatsheet

**KV cache memory**

```text
KV bytes = 2 * num_layers * num_kv_heads * head_dim * seq_len * batch * bytes_per_value
```

- Leading `2` = K and V.
- MHA: `num_kv_heads = num_query_heads`.
- GQA/MQA: `num_kv_heads` chhota, isliye cache chhota.
- FP16 = 2 bytes, FP8/INT8 = 1 byte.

Example, Llama-2-7B MHA, 32 layers, 32 KV heads, head_dim 128, seq 4096, batch 1, FP16:

```text
2 * 32 * 32 * 128 * 4096 * 1 * 2 = 2.15 GB
```

**Weights memory**

```text
weights bytes = params * bytes_per_weight
7B FP16 ≈ 14 GB
8B FP16 ≈ 16 GB
```

**Arithmetic intensity**

```text
intensity = FLOPs / bytes moved from memory
```

Decode, batch=1: har weight lagbhag ek baar use hota hai. FLOPs ≈ 2 * params, bytes ≈ params * bytes_per_weight.

- FP16 decode intensity ≈ 1 FLOP/byte
- FP8 decode intensity ≈ 2 FLOP/byte
- Batch badhne se intensity badhti hai, kyunki wahi weights kai requests ke kaam aate hain.

**TTFT vs TPOT**

- **TTFT** (Time To First Token): pehla token aane ka time. Prefill dominate karta hai.
- **TPOT** (Time Per Output Token): har agla token. Decode + memory bandwidth dominate karta hai.
- **Throughput**: tokens / second, aksar batch ke saath badhta hai, latency ke cost pe.

**Roofline rule**

Har GPU ki do roofs hain: peak compute (FLOPs/s) aur memory bandwidth (bytes/s).

```text
attainable performance = min(peak FLOPs/s, intensity * bandwidth)
```

Intensity ridge point se kam ho to kernel **memory-bound**. Zyada ho to **compute-bound**. Decode aksar memory-bound. Prefill aksar compute-bound.

## Labs

| File | Stage | Kya karta hai |
| --- | --- | --- |
| [`labs/stage1_kv_cache_calc.py`](labs/stage1_kv_cache_calc.py) | 1 | 7B MHA aur 8B GQA weights + KV cache, seq/batch, FP16 vs FP8 |

## Verified sources

- [Inference Engineering by Philip Kiely (Baseten)](https://www.baseten.co/inference-engineering/book/)
- [Transformer Inference Arithmetic — Kipply](https://kipp.ly/transformer-inference-arithmetic/)
- [vLLM PagedAttention Blog](https://vllm.ai/blog/2023-06-20-vllm)
- [PagedAttention Paper — arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- [FlashAttention Paper — arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
- [Inference: Memory Optimizations — ML@Scale](https://www.machinelearningatscale.com/llm-inference-at-scale/inference-memory-optimizations/)
- [Modal GPU Glossary — Roofline Model](https://modal.com/gpu-glossary/perf/roofline-model)
- [Modal GPU Glossary — Tensor Core](https://modal.com/gpu-glossary/device-hardware/tensor-core)
- [Modal GPU Glossary — CUDA Programming Model](https://modal.com/gpu-glossary/device-software/cuda-programming-model)
- [TensorTonic LLM Optimization Handbook](https://github.com/TensorTonic/llm-optimization-handbook)
- [RitOnchain LLM Inference Engineering](https://github.com/RitOnchain/llm-inference-engineering)
- [The LLM Inference Engineer Roadmap — Fanout](https://fanout.sh/blog/llm-inference-engineer-roadmap)

## Repo layout

```text
.
├── README.md
├── index.html
├── .nojekyll
├── assets/
│   ├── llm_inference_engineering_roadmap.png
│   └── inference_physics_visual.png
└── labs/
    └── stage1_kv_cache_calc.py
```
