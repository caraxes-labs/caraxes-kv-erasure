# Caraxes KV Erasure

**Line-rate GPU parity generator & blind SDC healer for disaggregated KV pools and training checkpoints (`> 90%` GDDR7 bandwidth, `0 B` temp copy, `BitDiff = 0`).**

![Caraxes KV Erasure Benchmark](charts/kv_erasure_benchmark.png)

## Why Disaggregated Inference & Hybrid-Model Clusters Need This

Moving KV-cache pages across PCIe Gen5 to CPU Reed-Solomon (`ISA-L`) caps throughput below `56 GB/s` and stalls decode. Meanwhile, modern hybrid architectures (such as `Qwen/Qwen4-35B-A3B-FP8`) store `101` non-contiguous KV and linear-recurrence state tensors of heterogeneous shapes, forcing expensive `torch.cat` copies before standard erasure encoders can run.

> **Cluster Failure Model (NOT a Permanent `+25%` Single-GPU VRAM Tax):** In multi-node clusters where whole-GPU / whole-node Xid failures dominate, Caraxes runs as an ultra-fast (`0.089 - 0.119 ms`, `0 B` temp copy) **on-the-fly in-GPU parity generator immediately before streaming parity shards to peer nodes or NVMe tiers over NVLink / GPUDirect RDMA** (surviving up to 4 peer-node drops with `< 0.62 ms` reconstruction), paired with an optional `3.639 ms / 4 GiB` background blind 1-/2-shard SDC scrubber.

## Verified Physical Blackwell Benchmarks (`NVIDIA RTX PRO 6000`, `sm_120`)

Every metric below is pinned to its exact testbed (see [`benchmarks/blackwell_receipt.json`](benchmarks/blackwell_receipt.json)):

| Benchmark & Exact Testbed | Baseline | Caraxes GPU Erasure SDK | Verification |
| :--- | :--- | :--- | :--- |
| **Cold Bulk Parity `4 GiB` `RS(20,16)`** (`>= 288 MiB` L2 flush) | PCIe Gen5 ceiling: `45.3 GB/s` (`94.9 ms`) | **`1,478.9 GB/s` (`92.6%` GDDR7)** physical RW (`1,109.2 GB/s` payload, `3.630 ms`) | 4-shard heal `3.723 ms`, `BitDiff = 0` |
| **Cold Bulk Parity `1 GiB` `RS(20,16)`** (`>= 288 MiB` L2 flush) | PCIe Gen5 ceiling: `44.5 GB/s` (`24.1 ms`) | **`1,424.9 GB/s` (`89.2%` GDDR7)** (`1,415.4 - 1,450.99 GB/s` across 1 GiB suites) | 4-shard heal `1.014 ms`, `BitDiff = 0` |
| **Zero-Copy 101-Tensor Parity Gen** (Live `Qwen/Qwen4-35B-A3B-FP8`, `62.9 - 72.35 MiB`) | `torch.cat` + encode: `0.249 - 0.3202 ms` | **`0.089 - 0.1488 ms` (`2.15x - 2.81x` faster; `2.32x` at `0.1177 ms`)** | `0 B` temp copy, `BitDiff = 0` |
| **Blind 1- & 2-Shard SDC Scrub** (`4.0 GiB`, unknown corrupted shard locations) | Unprotected HBM / silent corruption | **`3.639 ms` full `4 GiB` scrub (`1,461.6 GB/s` / `91.5%` GDDR7 encode)** | **`1,000/1,000` 1-err + `500/500` 2-err** (incl. 50 additive-zero cancellations) healed, `BitDiff = 0` |
| **Live 4-Shard Kill & Heal** (Live `Qwen/Qwen4-35B-A3B-FP8` & prime `509/513/1021` 101 tensors) | Unhealed: `1 / 16` tokens match (`11.125` max logit diff)<br>4K prefill recompute: `2,980.83 ms` | **`0.179 ms` Qwen4 heal (`16,655x` vs recompute); `4.46x` prime-101 encode** | **`16 / 16` exact token match**, `max_logit_diff = 0.0`, `BitDiff = 0` |

### Comparison with Prior GPU Erasure Systems (`GhostServe`, `GEM`, `G-CRS` / `PErasure`)

GPU erasure coding for storage and LLM fault tolerance is an active systems area. Rather than claiming the concept is new, Caraxes targets three concrete engineering gaps left open by prior systems on Blackwell (`sm_120`):

| System | Primary Focus & Placement | Key Architectural Difference vs Caraxes KV Erasure |
| :--- | :--- | :--- |
| **`GhostServe` (MLSys 2026)** | Fault-tolerant long-context LLM serving; builds and stores KV parity shards in **host RAM** across PCIe | Host-side staging is bounded by PCIe Gen5 (`~45-56 GB/s`). Caraxes computes parity **in-GPU on the fly at `1,461.6 - 1,478.9 GB/s` (`91.5%-92.6%` GDDR7)** directly over `101` non-contiguous hybrid-LLM tensors (`0 B` `torch.cat`) immediately before NVLink / RDMA egress. |
| **`GEM` (FAST'27 preprint)** | Wide-stripe erasure-coded GPU memory for infrequently updated **training states** (weights / optimizer) | Caraxes separates training-state compaction (`6.03125 B/p`, `1.99x` canonical checkpoints in [`caraxes-exact-optim`](https://github.com/caraxes-labs/caraxes-exact-optim)) from inference-speed **zero-copy KV parity + blind 1-/2-shard SDC healing** (`1,000+500` unknown corrupted shards, `BitDiff = 0`). |
| **`Gibraltar` / `PErasure` / `G-CRS`** | Academic GPU Reed-Solomon libraries on flat contiguous storage buffers | Require flat contiguous packing (`torch.cat` tax on hybrid models), omit blind 2-shard SDC location recovery, and ship without Blackwell `sm_120` 0-spill builds or machine-checked Lean 4 / Z3 bounds. |

### Honest Trade-Off: Shared-Prefix Split-KV Attention Prototype

In our companion shared-prefix exact attention benchmark (`B=64, H_kv=8, H_q=32, D=128`, Blackwell `sm_120`):
- At **`L = 128K`**, our prototype beats cuDNN expanded attention **`5.08x`** (`0.9987 ms` vs `5.0711 ms`), **but honestly loses `0.92x` against Triton Shared-Prefix Split-KV (`0.9987 ms` vs `0.9234 ms`)**.
- At **`L = 256K`**, it crosses over to **`1.23x` faster than Triton Split-KV** (`1.4242 ms` vs `1.7502 ms`, **`6.96x`** vs cuDNN). We publish the `128K` loss openly rather than cherry-picking only `>= 256K`.

## Reproduce the 101-Tensor Copy Tax on Your Own GPU (5 Seconds)

```bash
python benchmarks/reproduce_baseline_pain.py

# Verify C-ABI struct alignment (sizeof + field offsets) and contract guards (pure Python ctypes):
python tests/test_c_abi_contract.py
```

## Public Evaluation Interface & Signed Receipt Provenance

- Zero-copy descriptor C-ABI header: [`include/caraxes_kv_erasure.h`](include/caraxes_kv_erasure.h)
- C-ABI alignment & `CFUNCTYPE` contract test suite: [`tests/test_c_abi_contract.py`](tests/test_c_abi_contract.py)
- Sanitized Blackwell telemetry receipt: [`benchmarks/blackwell_receipt.json`](benchmarks/blackwell_receipt.json)
- Full 64-char SHA-256 anchors of raw signed Blackwell logs (provided unredacted in the evaluation data room):
  - Unified multi-module Blackwell suite: `e627d831df3a4b67c8c7f8de9231045121cd1323baacf0218f3bccce66fe1b20`
  - Shared-Prefix Split-KV run: `9b28990fc1718d6478ebabdb9fe3eb51d0ce9018e90b4884b605b7f57382aa0c`

## Cluster Pilot & Security Audit Model

Proprietary CUDA core. For cluster pilots, **source-available CUDA audit and reproducible builds inside your security perimeter** are supported alongside full Lean 4 / Z3 scripts. Contact `caraxeslabs@protonmail.com` to evaluate zero-copy on-the-fly parity generation and live 4-shard healing inside your inference serving engine.

## Formal Verification (Module Scope)

This module is covered by **7 dedicated Lean 4 theorems** and **3 dedicated Z3 scopes** *(part of the 45-theorem Lean 4.36.0 / 22-scope Z3 5.5.0 Caraxes core suite; `0 sorry`, `0 axiom`, `0 admit`, `0 native_decide`, `0` warnings; every Z3 scope checked with both `sat` preconditions and `unsat` safety negation)*:

| Verified Black-Box Invariant | Formal Engine | Explicit Boundary Assumptions |
| :--- | :--- | :--- |
| **Exact constant-time erasure-arithmetic reduction equivalence** | Lean 4.36.0 (4 theorems) + Z3 5.5.0 | Full unsigned accumulator input range |
| **Multi-GPU collective zero-overflow reduction bound** | Lean 4.36.0 + Z3 5.5.0 | Bounded multi-GPU collective reduction width |
| **Multi-shard erasure recovery margin** | Lean 4.36.0 | Erased shard count `<= parity_shards` (up to 4 erasures) |
| **Zero-overflow packed-lane injectivity** | Lean 4.36.0 + Z3 5.5.0 | Bounded finite tensor payload elements |

## License

Proprietary evaluation materials. See [`LICENSE`](LICENSE).
