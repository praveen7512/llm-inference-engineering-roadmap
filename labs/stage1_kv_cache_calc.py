#!/usr/bin/env python3
"""Stage 1 starter lab: model weights + KV cache memory.

Run:
    python3 labs/stage1_kv_cache_calc.py

Compares Llama-2-7B (MHA) and Llama-3-8B (GQA) across sequence lengths
and batch sizes, for FP16 and FP8 KV cache.

Formula (bytes):
    KV cache = 2 * layers * kv_heads * head_dim * seq_len * batch * bytes_per_value
    weights  = params * bytes_per_weight

The leading 2 is for K and V.
GQA stores fewer KV heads than query heads, so its cache is smaller.
"""

from __future__ import annotations

GB = 1_000_000_000  # decimal GB, the unit GPU memory is usually quoted in

MODELS = [
    {
        "name": "Llama-2-7B",
        "attn": "MHA",
        "params": 7_000_000_000,
        "layers": 32,
        "q_heads": 32,
        "kv_heads": 32,
        "head_dim": 128,
    },
    {
        "name": "Llama-3-8B",
        "attn": "GQA",
        "params": 8_000_000_000,
        "layers": 32,
        "q_heads": 32,
        "kv_heads": 8,
        "head_dim": 128,
    },
]

# KV cache element size. Weights are shown separately in FP16 and FP8.
KV_DTYPES = {"FP16": 2, "FP8": 1}
SEQ_LENS = [512, 2048, 4096, 8192]
BATCHES = [1, 4, 8]


def weights_gb(params: int, bytes_per_weight: int) -> float:
    return params * bytes_per_weight / GB


def kv_cache_bytes(
    layers: int,
    kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch: int,
    bytes_per_value: int,
) -> int:
    return 2 * layers * kv_heads * head_dim * seq_len * batch * bytes_per_value


def fmt_gb(value: float) -> str:
    return f"{value:8.2f}"


def main() -> None:
    print("Stage 1 lab: weights + KV cache memory")
    print("KV bytes = 2 * layers * kv_heads * head_dim * seq_len * batch * bytes")
    print("Units: decimal GB (1 GB = 1e9 bytes). Param counts are nominal 7B / 8B.\n")

    print("=== Model weights ===")
    print(f"{'model':<16} {'attn':<6} {'params':>8} {'FP16 GB':>10} {'FP8 GB':>10}")
    for m in MODELS:
        print(
            f"{m['name']:<16} {m['attn']:<6} {m['params']/1e9:7.0f}B "
            f"{fmt_gb(weights_gb(m['params'], 2))} {fmt_gb(weights_gb(m['params'], 1))}"
        )

    print("\n=== KV cache (GB) ===")
    header = (
        f"{'model':<16} {'attn':<5} {'kv':<5} {'seq':>6} {'batch':>6} "
        f"{'FP16 KV':>9} {'FP8 KV':>9} {'FP16 total':>11}"
    )
    print(header)
    print("-" * len(header))

    for m in MODELS:
        w_fp16 = weights_gb(m["params"], 2)
        for seq in SEQ_LENS:
            for batch in BATCHES:
                kv_fp16 = kv_cache_bytes(
                    m["layers"], m["kv_heads"], m["head_dim"], seq, batch, KV_DTYPES["FP16"]
                ) / GB
                kv_fp8 = kv_cache_bytes(
                    m["layers"], m["kv_heads"], m["head_dim"], seq, batch, KV_DTYPES["FP8"]
                ) / GB
                print(
                    f"{m['name']:<16} {m['attn']:<5} {m['kv_heads']:<5} {seq:6d} {batch:6d} "
                    f"{kv_fp16:9.2f} {kv_fp8:9.2f} {w_fp16 + kv_fp16:11.2f}"
                )
        print()

    # Same architecture, only KV heads change: shows why GQA saves memory.
    print("=== MHA vs GQA on the same 8B shape (32 layers, head_dim 128, FP16 KV) ===")
    print("MHA uses 32 KV heads. GQA uses 8 KV heads. Ratio should be 32/8 = 4x.\n")
    print(f"{'seq':>6} {'batch':>6} {'MHA KV GB':>10} {'GQA KV GB':>10} {'saved':>8}")
    layers, head_dim = 32, 128
    for seq in SEQ_LENS:
        for batch in (1, 8):
            mha = kv_cache_bytes(layers, 32, head_dim, seq, batch, 2) / GB
            gqa = kv_cache_bytes(layers, 8, head_dim, seq, batch, 2) / GB
            print(f"{seq:6d} {batch:6d} {mha:10.2f} {gqa:10.2f} {mha / gqa:7.1f}x")

    print("\nDecode arithmetic intensity (batch=1, weights read once per token):")
    print("  FLOPs ~= 2 * params, bytes ~= params * bytes_per_weight")
    print("  FP16 intensity ~= 2/2 = 1 FLOP/byte")
    print("  FP8  intensity ~= 2/1 = 2 FLOP/byte")
    print("  Batch badhao to intensity lagbhag batch ke saath badhti hai,")
    print("  jab tak compute roof hit na ho.")
    print("\nYAAD RAKHO: weights fixed hain, KV cache seq_len aur batch ke saath linear badhta hai.")
    print("GQA aur FP8 KV cache dono memory bachate hain.")


if __name__ == "__main__":
    main()
