"""Launch the FlagTree-built SAM global Attention in the SGLang worker stream."""

import ctypes
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
from triton.runtime.driver import driver


SHAPES = {40: (16, 12, 1600, 64), 64: (1, 12, 4096, 64)}


@lru_cache(maxsize=1)
def _launch_api():
    api = ctypes.CDLL("libmusa.so.1")
    launch = api.muLaunchKernel
    pointer = ctypes.c_void_p
    uint = ctypes.c_uint
    launch.argtypes = [
        pointer, uint, uint, uint, uint, uint, uint, uint, pointer,
        ctypes.POINTER(pointer), ctypes.POINTER(pointer),
    ]
    launch.restype = ctypes.c_int
    return launch


@lru_cache(maxsize=None)
def _load_kernel(height, device):
    root = Path(os.environ.get(
        "SGLANG_FL_OCR_OP065_ARTIFACTS", Path(__file__).with_name("ocr_artifacts") / "op065",
    ))
    manifest = json.loads((root / "build.json").read_text())
    if manifest["target"] != {"backend": "musa", "arch": 31, "warp_size": 32}:
        raise RuntimeError(f"Unexpected OP065 target {manifest['target']}")
    entry = manifest["kernels"][str(height)]
    binary = (root / entry["binary"]).read_bytes()
    if sha256(binary).hexdigest() != entry["sha256"]:
        raise RuntimeError(f"OP065 grid {height} binary checksum mismatch")
    handles = driver.active.utils.load_binary(entry["name"], binary, entry["shared"], device)
    return entry, handles



def _pack_mubin_params(arguments, entry):
    scratch_count = entry.get("scratch_pointer_count", 0)
    if scratch_count:
        if scratch_count != 2 or entry["global_scratch_size"] or entry["profile_scratch_size"]:
            raise RuntimeError("Unexpected FlagTree AOT scratch requirements")
        arguments = (*arguments, ctypes.c_void_p(), ctypes.c_void_p())
    params = (ctypes.c_void_p * len(arguments))(*(ctypes.addressof(arg) for arg in arguments))
    return arguments, params


def sam_relpos_musa(q, k, v, rel_h, rel_w, height, width):
    """The caller checks BF16 shape, strides and device before dispatch."""
    with torch.musa.device(q.device):
        output = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        config, handles = _load_kernel(height, q.device.index)
        tensors = (q.contiguous(), k.contiguous(), v.contiguous(),
                   rel_h.contiguous(), rel_w.contiguous(), output)
        arguments = tuple(ctypes.c_void_p(tensor.data_ptr()) for tensor in tensors)
        arguments, params = _pack_mubin_params(arguments, config)
        stream = torch.musa.current_stream(q.device).musa_stream
        status = _launch_api()(
            handles[1], *config["grid"], config["threads"], 1, 1,
            config["shared"], stream, params, None,
        )
        if status:
            raise RuntimeError(f"OP065 MUSA launch failed for grid {height}, status {status}")
    return output


def active_binary(height, device):
    entry, _ = _load_kernel(height, device)
    return entry["sha256"]
