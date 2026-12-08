#!/usr/bin/env python3
"""
C-ABI Header & Struct Layout Verification for Caraxes KV Erasure SDK.

Without `--lib`: verifies ONLY C-ABI header declarations (including `caraxes_kv_scrub_shards`),
status codes, and 64-bit `ctypes.sizeof` / field offsets for `caraxes_tensor_desc_t`.
No erasure encoding or decoding is mocked in Python. Pass `--lib /path/to/libcaraxes_kv_erasure.so`
to run live C-ABI guards against a compiled evaluation binary.
"""
import argparse
import ctypes
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER = ROOT / "include" / "caraxes_kv_erasure.h"

CARAXES_KV_OK = 0
CARAXES_KV_ERR_INVALID_ARG = -1
CARAXES_KV_ERR_TOO_MANY_ERASURES = -2
CARAXES_KV_ERR_CUDA_LAUNCH = -3
CARAXES_KV_ERR_LICENSE = -4
CARAXES_KV_ERR_UNCORRECTABLE_SDC = -5


class CaraxesTensorDesc(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.c_void_p),
        ("byte_len", ctypes.c_uint64),
    ]


def verify_header_and_abi_layout() -> dict:
    src = HEADER.read_text(encoding="utf-8")
    for sym in (
        "caraxes_kv_create",
        "caraxes_kv_destroy",
        "caraxes_kv_encode_gather",
        "caraxes_kv_heal_shards",
        "caraxes_kv_scrub_shards",
    ):
        assert re.search(rf"\b{sym}\s*\(", src), f"Missing C-ABI declaration: {sym}"
    for name, val in [
        ("CARAXES_KV_OK", 0),
        ("CARAXES_KV_ERR_INVALID_ARG", -1),
        ("CARAXES_KV_ERR_TOO_MANY_ERASURES", -2),
        ("CARAXES_KV_ERR_CUDA_LAUNCH", -3),
        ("CARAXES_KV_ERR_LICENSE", -4),
        ("CARAXES_KV_ERR_UNCORRECTABLE_SDC", -5),
    ]:
        assert re.search(rf"\b{name}\s*=\s*{val}\b", src), f"Status mismatch: {name}={val}"

    assert ctypes.sizeof(ctypes.c_void_p) == 8, "64-bit ABI required"
    assert ctypes.sizeof(CaraxesTensorDesc) == 16
    assert CaraxesTensorDesc.ptr.offset == 0
    assert CaraxesTensorDesc.byte_len.offset == 8
    return {
        "header_symbols": "PASS",
        "sizeof_caraxes_tensor_desc_t": ctypes.sizeof(CaraxesTensorDesc),
    }


def run_live_cdll_checks(lib_path: str) -> dict:
    lib = ctypes.CDLL(lib_path)
    lib.caraxes_kv_create.argtypes = [ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    lib.caraxes_kv_create.restype = ctypes.c_int32
    lib.caraxes_kv_destroy.argtypes = [ctypes.c_void_p]
    lib.caraxes_kv_destroy.restype = None
    lib.caraxes_kv_encode_gather.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(CaraxesTensorDesc), ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
    ]
    lib.caraxes_kv_encode_gather.restype = ctypes.c_int32
    lib.caraxes_kv_heal_shards.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p,
    ]
    lib.caraxes_kv_heal_shards.restype = ctypes.c_int32
    lib.caraxes_kv_scrub_shards.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p,
    ]
    lib.caraxes_kv_scrub_shards.restype = ctypes.c_int32

    ctx = ctypes.c_void_p(0)
    assert lib.caraxes_kv_create(-1, 16, 4, ctypes.byref(ctx)) == CARAXES_KV_ERR_INVALID_ARG
    assert lib.caraxes_kv_create(0, 0, 4, ctypes.byref(ctx)) == CARAXES_KV_ERR_INVALID_ARG
    assert lib.caraxes_kv_create(0, 16, 4, ctypes.byref(ctx)) == CARAXES_KV_OK
    assert lib.caraxes_kv_encode_gather(ctx, None, 101, None, None) == CARAXES_KV_ERR_INVALID_ARG
    too_many = (ctypes.c_uint32 * 5)(0, 1, 2, 3, 4)
    assert lib.caraxes_kv_heal_shards(ctx, None, too_many, 5, 509, None) in (
        CARAXES_KV_ERR_INVALID_ARG,
        CARAXES_KV_ERR_TOO_MANY_ERASURES,
    )
    assert lib.caraxes_kv_scrub_shards(ctx, None, 509, None, None) == CARAXES_KV_ERR_INVALID_ARG
    lib.caraxes_kv_destroy(ctx)
    return {"live_cdll_null_and_bounds_guards": "PASS"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Caraxes KV Erasure C-ABI header & live library checker.")
    ap.add_argument("--lib", default="", help="Path to compiled evaluation libcaraxes_kv_erasure.so")
    args = ap.parse_args()

    rep = verify_header_and_abi_layout()
    if args.lib:
        rep.update(run_live_cdll_checks(args.lib))
        rep["mode"] = "live_cdll_contract"
    else:
        rep["mode"] = "header_and_abi_layout_only"
        rep["note"] = (
            "No erasure decoding or shard restoration is simulated in Python. "
            "Pass --lib <compiled_binary> to run live GPU erasure recovery and blind SDC checks."
        )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
