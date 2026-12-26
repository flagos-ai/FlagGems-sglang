"""Launch the FlagTree request-to-token table writer on the caller's MUSA stream."""

import ctypes
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
from triton.runtime.driver import driver

from flaggems_sglang.ops.ocr_sam_relpos import _launch_api, _pack_mubin_params


@lru_cache(maxsize=None)
def active_kernel(device):
    root = Path(os.environ.get(
        "SGLANG_FL_OCR_OP067_ARTIFACTS", Path(__file__).with_name("ocr_artifacts") / "op067",
    ))
    meta = json.loads((root / "build.json").read_text())
    if meta["target"] != {"backend": "musa", "arch": 31, "warp_size": 32}:
        raise RuntimeError("OP067 requires the MP31 FlagTree artifact")
    binary = (root / meta["binary"]).read_bytes()
    if sha256(binary).hexdigest() != meta["sha256"]:
        raise RuntimeError("OP067 binary checksum mismatch")
    return meta, driver.active.utils.load_binary(meta["name"], binary, meta["shared"], device)


def write_req_to_token(table, req_indices, prefix_ptrs, prefix_lens, seq_lens, extend_lens, cache_locs):
    tensors = (table, req_indices, prefix_ptrs, prefix_lens, seq_lens, extend_lens, cache_locs)
    with torch.musa.device(table.device):
        meta, handles = active_kernel(table.device.index)
        arguments = tuple(ctypes.c_void_p(t.data_ptr()) for t in tensors) + (ctypes.c_int64(table.stride(0)),)
        arguments, params = _pack_mubin_params(arguments, meta)
        stream = torch.musa.current_stream(table.device).musa_stream
        status = _launch_api()(handles[1], req_indices.numel(), 1, 1, meta["threads"], 1, 1,
                               meta["shared"], stream, params, None)
    if status:
        raise RuntimeError(f"OP067 MUSA launch failed, status {status}")
