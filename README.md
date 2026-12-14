# Caraxes KV & Hybrid-State Erasure

Zero-copy GPU Reed-Solomon `RS(20,16)` parity generation and blind 1-/2-error SDC decoding over separately allocated hybrid-LLM state tensors (`92.6%` of `1,597 GB/s` RTX PRO 6000 Server Edition GDDR7, `0 B` temporary copy, `BitDiff = 0`).

![Caraxes KV Erasure Benchmark](charts/kv_erasure_benchmark.png)

## Primary Target: Overwritten Recurrent States in Hybrid LLMs

In standard transformer KV caches, new tokens append incrementally. In modern hybrid architectures such as `Qwen/Qwen4-35B-A3B-FP8` (30 Gated DeltaNet layers + 10 Full Attention layers), linear-recurrence state matrices are **overwritten in-place every step** across `101` separately allocated GPU tensors of heterogeneous shapes. Protecting these states forces frequent full-stripe parity recomputation, where naive `torch.cat` packing wastes both memory bandwidth and VRAM.

Caraxes ingests a device descriptor table (`caraxes_tensor_desc_t[101]`) directly inside a single coalesced `sm_120` kernel (`0 B` intermediate packing buffer) and supports unknown-location 1- and 2-shard error decoding at line rate.

### Deployment Scope & Network Bottleneck Disclosure

- **Multi-node failover (cross-GPU stripes):** Surviving a whole-GPU drop requires striping shards across peer GPUs or shipping parity over `400G NIC (~50 GB/s)` / `PCIe Gen5 x16 (~50-60 GB/s)`. In that remote-egress path, network/PCIe transfer dominates total recovery latency over local GPU encode (`1.48 TB/s`). All reconstruction latencies below (`0.179 ms` / `0.617 ms` / `3.723 ms`) measure **single-GPU compute only, excluding cross-node shard gather**.
- **Blind SDC scrubbing mode (`caraxes_kv_scrub_shards`):** Scrubbing unknown 1- and 2-shard corruptions requires co-located parity shards (`+25%` VRAM overhead) and protects strictly against **post-encode memory/bus errors**; pre-encode ALU / Tensor Core computation faults are already baked into data before encoding.

## Single-GPU Blackwell Measurements (`NVIDIA RTX PRO 6000 Server Edition`, `sm_120`)

Denominator: **`1,597 GB/s` physical GDDR7 peak (Server Edition)**. On the Workstation Edition (`1,792 GB/s`), `1,478.9 GB/s` corresponds to `82.5%` of peak. See [`benchmarks/blackwell_receipt.json`](benchmarks/blackwell_receipt.json):

| Benchmark & Scope | Reference Baseline | Caraxes GPU Kernel | Verification |
| :--- | :--- | :--- | :--- |
| **Cold Bulk `4 GiB` `RS(20,16)`** (`>= 288 MiB` L2 flush) | PCIe Gen5 D2H ceiling: `45.3 GB/s` (`94.9 ms`) | **`1,478.9 GB/s` (`92.6%` of `1,597 GB/s` Server Ed.)** physical RW; **`1,183.2 GB/s` payload** (`16/20`, `3.630 ms`) | Single-GPU 4-shard heal `3.723 ms`, `BitDiff = 0` |
| **Cold Bulk `1 GiB` `RS(20,16)`** (`>= 288 MiB` L2 flush) | PCIe Gen5 D2H ceiling: `44.5 GB/s` (`24.1 ms`) | **`1,424.9 GB/s` (`89.2%` of `1,597 GB/s`)** physical RW; **`1,139.9 GB/s` payload** (`0.942 ms`; `1,415.4 - 1,450.99 GB/s` across runs) | Single-GPU 4-shard heal `1.014 ms`, `BitDiff = 0` |
| **Zero-Copy 101-Tensor Parity Gen** (`Qwen/Qwen4-35B-A3B-FP8`, `62.9 - 72.35 MiB`) | `torch.cat` + encode: `0.249 - 0.3202 ms` | **`0.089 - 0.1488 ms` (`2.15x - 2.81x` faster; `2.32x` at `0.1177 ms` vs `0.2732 ms`)** | `0 B` temp copy, `BitDiff = 0` |
| **Blind 1- & 2-Shard SDC Scrub** (`4.0 GiB`, `+25%` co-located parity) | Unprotected HBM / silent memory corruption | **`3.639 ms` full `4 GiB` scrub** (`1,475.3 GB/s` / `92.4%` GDDR7; companion `4 GiB` encode `3.673 ms` / `1,461.6 GB/s`) | **`1,000/1,000` 1-err + `500/500` 2-err** (incl. 50 additive-zero cancellations) healed, `BitDiff = 0` |
| **Single-GPU 4-Shard Kill & Heal** (`Qwen/Qwen4-35B-A3B-FP8` & prime `509/513/1021` 101 tensors) | Unhealed: `1 / 16` tokens match (`11.125` max logit diff) | **`0.179 ms`** Qwen4 single-GPU compute heal (`0.617 ms` prime-101, `4.46x` prime encode; excludes network gather) | **`16 / 16` exact token match**, `max_logit_diff = 0.0`, `BitDiff = 0` |

### Cross-Architecture Measurements (`NVIDIA A100-SXM4-80GB`, `sm_80`)

Compiled with `nvcc 13.0` (`--fmad=false -Xptxas=-v`, `0 B` spill) and timed after a `320 MiB` L2 flush against a measured steady cold copy baseline of `1,702.2 GB/s` (`2,039 GB/s` datasheet peak; see [`benchmarks/a100_sm80_receipt.json`](benchmarks/a100_sm80_receipt.json)):

| Kernel (`sm_80`) | Geometry / Payload | Measured Latency & Throughput | HBM Utilization | Verification |
| :--- | :--- | :--- | :--- | :--- |
| **`RS(61,55)` over `F_{2^61-1}`** (`10.91%` symbol parity, vectorized `uint4` branchless Horner) | `2,457,619` prime lanes (`1,199.32 MB` total I/O; pre-packed `< 2^61-1` field words) | **`0.993 ms` (`1,207.4 GB/s`)** | **`70.9%`** of measured copy (`59.2%` datasheet) | `BitDiff = 0` vs exact `M61` oracle (incl. odd tail); `300/300` 1-/2-/3-error blind oracle heals |
| **`RS(20,16)` over `GF(2^8)`** (SWAR `uint4` bulk `4 GiB` / `1 GiB`) | `4 GiB` / `1 GiB` raw bytes (`+25%` parity) | **`4.895 ms` (`1,096.8 GB/s` RW; `877.5 GB/s` payload)**<br>`1.240 ms` (`1,082.3 GB/s` RW on `1 GiB`) | `64.4%` / `63.6%` of measured copy | `BitDiff = 0` vs exact `GF(2^8)` oracle + 4-shard erasure heal |
| **101-Tensor Zero-Copy `RS(20,16)`** (`__shared__` descriptor table) | `68.09 MiB` across `101` separate tensors | **`0.2877 ms`** vs `0.3164 ms` `torch.cat` + encode (`1.10x`, prototype binary-search gather) | `0 B` temp copy | `BitDiff = 0` vs contiguous encode |

*Field-packing scope note:* `RS(61,55)` over `F_{2^61-1}` operates natively on 61-bit field words (`< 2^61 - 1`), which suits prime-field/bit-packed streams; raw byte-aligned BF16/FP8 KV buffers require either bit-repacking (`+6.25%` to `+12.5%` packing overhead) or byte-native `GF(2^8)` wide stripes (`n <= 255`, zero repacking).

### Comparison with Prior GPU Erasure Systems (`GhostServe`, `GEM`, `G-CRS` / `PErasure`)

| System | Design & Placement | Accurate Comparison vs Caraxes |
| :--- | :--- | :--- |
| **`GhostServe` (MLSys 2026, `arXiv:2605.00831`)** | End-to-end fault-tolerant serving (`8x H200`, `8+2` over NVLink): runs fused CUDA parity kernels on GPU and streams finished parity to host RAM over PCIe | Both systems encode on GPU and hit the same PCIe/NIC ceiling when moving parity off-GPU. Caraxes adds: (1) zero-copy `101`-tensor gather for overwritten hybrid `Gated DeltaNet` states, and (2) unknown-location 1-/2-error SDC decoding (not only known erasures). End-to-end serving throughput/latency benchmarks under live GPU drops remain to be run on multi-GPU clusters. |
| **`GEM` (FAST'27 preprint)** | Wide-stripe in-GPU erasure coding (`~0.3%` VRAM overhead) for infrequently updated training weights and optimizer states | Caraxes targets frequently overwritten inference states rather than static training checkpoints (for training checkpoint compaction, see [`caraxes-exact-optim`](https://github.com/caraxes-labs/caraxes-exact-optim)). |
| **`Gibraltar` / `PErasure` / `G-CRS`** | GPU Reed-Solomon libraries over flat contiguous buffers | Require contiguous `torch.cat` staging for heterogeneous hybrid-model tensors and do not include blind 2-error unknown-location GPU decoders. |

### Companion Shared-Prefix Split-KV Prototype Trade-Off

In our companion shared-prefix attention microbenchmark (`B=64, H_kv=8, H_q=32, D=128`, Blackwell `sm_120`):
- At **`L = 128K`**, the prototype beats cuDNN expanded attention `5.08x` (`0.9987 ms` vs `5.0711 ms`), but **loses `0.92x` to Triton Shared-Prefix Split-KV (`0.9987 ms` vs `0.9234 ms`)**.
- At **`L = 256K`**, it crosses over to **`1.23x` vs Triton Split-KV** (`1.4242 ms` vs `1.7502 ms`, `6.96x` vs cuDNN).

## Local Reproduction & C-ABI Header Checks

```bash
# Measure the 101-tensor torch.cat copy tax on your own GPU (with 256 MiB L2 flush):
python benchmarks/reproduce_baseline_pain.py

# Verify C-ABI declarations and struct alignment (header/layout only without --lib):
python tests/test_c_abi_contract.py
```

## Public Interfaces & SHA-256 Receipt Anchors

- C-ABI header (encode, heal, blind scrub): [`include/caraxes_kv_erasure.h`](include/caraxes_kv_erasure.h)
- Header/layout & live `--lib` contract checker: [`tests/test_c_abi_contract.py`](tests/test_c_abi_contract.py)
- Sanitized telemetry: [`benchmarks/blackwell_receipt.json`](benchmarks/blackwell_receipt.json), [`benchmarks/a100_sm80_receipt.json`](benchmarks/a100_sm80_receipt.json)
- Raw hardware log SHA-256 anchors (unredacted logs available during pilot evaluation):
  - Blackwell unified suite: `e627d831df3a4b67c8c7f8de9231045121cd1323baacf0218f3bccce66fe1b20`
  - Blackwell Shared-Prefix Split-KV run: `9b28990fc1718d6478ebabdb9fe3eb51d0ce9018e90b4884b605b7f57382aa0c`
  - A100 `sm_80` `1.21 TB/s RS(61,55)` & `RS(20,16)` suite: `eb2e82962b229913d3dbe5cb4b9179fd2fa9cc309f47c25eeefb061faa65d9a9`
  - A100 `sm_80` 101-tensor `__shared__` zero-copy run: `fdd9f716c7f9134e4927b5f86f912bb2ec8504e04d6deb060fdcf387b213763d`
  - A100 `sm_80` 3-error `M61` oracle run: `ca4c03bc5341d400c9b4e268f8d84ab4db866fcb68e550636836b1ca929f8246`

## Errata

- 2026-12-08 summary errata: Raw Blackwell log files and their 64-char SHA-256 anchors (`e627d831...` and `9b28990f...`) are unchanged (measured `3.630 ms / 1,478.9 GB/s` and `0.942 ms / 1,424.9 GB/s`). Earlier summaries multiplied physical RW by `3/4` instead of `16/20` for `RS(20,16)` `payload_encode_gbs` (corrected: `1,109.2 -> 1,183.2 GB/s` and `1,068.7 -> 1,139.9 GB/s`) and included an eager-prefill recompute ratio (`16,655x`), which was removed in favor of raw single-GPU compute heal latency (`0.179 ms`).
- 2026-12-14 summary errata: Corrected `4 GiB` blind SDC scrub bandwidth annotation from the companion encode rate (`1,461.6 GB/s` at `3.673 ms`) to the exact scrub rate (`1,475.3 GB/s` / `92.4%` GDDR7 at `3.639 ms`).

## Formal Verification Scope

The finite-field and erasure arithmetic specification is covered by **7 Lean 4.36.0 theorems** and **3 non-vacuous Z3 5.5.0 scopes** (`0 sorry`, `0 axiom`, `0 admit`, `0 native_decide`): constant-time arithmetic reduction equivalence, bounded collective zero-overflow, `<= 4`-shard recovery margin, and packed-lane injectivity. Proofs verify the mathematical arithmetic model, not CUDA kernel pointer safety or race freedom.

## Evaluation & License

Proprietary CUDA core. Challenge-response tests on customer-supplied tensors and source-available security audits inside the customer's perimeter are available via `caraxeslabs@protonmail.com`. See [`LICENSE`](LICENSE).
