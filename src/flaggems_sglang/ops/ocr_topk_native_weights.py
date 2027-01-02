"""Launch the FlagTree-compiled OCR TopK with native MUSA FP32 normalization."""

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
def _kernel(device):
    directory = Path(os.environ.get(
        "SGLANG_FL_OCR_OP066_ARTIFACTS", Path(__file__).with_name("ocr_artifacts") / "op066",
    ))
    entry = json.loads((directory / "build.json").read_text())
    if entry["target"] != {"backend": "musa", "arch": 31, "warp_size": 32}:
        raise RuntimeError("OP066 requires MP31 FlagTree artifacts")
    binary = (directory / entry["binary"]).read_bytes()
    if sha256(binary).hexdigest() != entry["sha256"]:
        raise RuntimeError("OP066 binary checksum mismatch")
    handles = driver.active.utils.load_binary(entry["name"], binary, entry["shared"], device)
    return entry, handles


def topk_native_weights(weights, ids, logits, renormalize):
    """Write the captured BF16 [18030,64], Top-6, unrenormalized case in place."""
    with torch.musa.device(logits.device):
        entry, handles = _kernel(logits.device.index)
        addresses = tuple(ctypes.c_void_p(t.data_ptr()) for t in (logits, ids, weights))
        addresses, params = _pack_mubin_params(addresses, entry)
        stream = torch.musa.current_stream(logits.device).musa_stream
        status = _launch_api()(handles[1], *entry["grid"], entry["threads"], 1, 1,
                               entry["shared"], stream, params, None)
        if status:
            raise RuntimeError(f"OP066 MUSA launch failed, status {status}")
