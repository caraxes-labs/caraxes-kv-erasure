#!/usr/bin/env python3
"""
Standalone Baseline Packing-Tax Reproduction for Caraxes KV Erasure SDK.

Measures on any PyTorch GPU (or CPU fallback) the contiguous `torch.cat` packing tax
and extra temporary VRAM overhead across 101 separately allocated heterogeneous
KV / recurrent state tensors (~68 MiB, mirroring Qwen4-35B-A3B layout), with a
256 MiB L2 cache flush on CUDA and decimal GB/s reporting.
"""
import json
import time


def run_101_tensor_cat_pain() -> dict:
    try:
        import torch
    except ImportError:
        return {"skipped": "Install PyTorch to measure live 101-tensor torch.cat overhead."}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tensors = []
    for i in range(101):
        n_bytes = 700_000 if (i % 4 == 0) else 660_000
        tensors.append(torch.randint(0, 256, (n_bytes,), dtype=torch.uint8, device=device))

    total_bytes = sum(t.numel() for t in tensors)
    total_mib = total_bytes / (1024.0 * 1024.0)
    l2_flush = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device="cuda") if device == "cuda" else None

    for _ in range(5):
        _ = torch.cat(tensors, dim=0)
    if device == "cuda":
        torch.cuda.synchronize()

    times_ms = []
    for _ in range(15):
        if l2_flush is not None:
            l2_flush.zero_()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            _ = torch.cat(tensors, dim=0)
            e1.record()
            torch.cuda.synchronize()
            times_ms.append(e0.elapsed_time(e1))
        else:
            t0 = time.perf_counter()
            _ = torch.cat(tensors, dim=0)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    med_ms = sorted(times_ms)[len(times_ms) // 2]
    eff_gbs = (2.0 * total_bytes / 1e9) / (med_ms * 1e-3) if med_ms > 0 else 0.0

    return {
        "device": device,
        "l2_flush_mib": 256.0 if device == "cuda" else 0.0,
        "tensor_count": len(tensors),
        "total_cache_mib": round(total_mib, 2),
        "torch_cat_median_ms": round(med_ms, 4),
        "torch_cat_effective_rw_gbs": round(eff_gbs, 2),
        "extra_temp_buffer_vram_mib": round(total_mib, 2),
    }


def main() -> None:
    print(json.dumps({"separate_101_tensor_cat_tax": run_101_tensor_cat_pain()}, indent=2))


if __name__ == "__main__":
    main()
