# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ABI-only scalar bindings for the frozen FlagCX MP31 device bitcode."""

import triton.language as tl

# The compiler's elementwise extern op currently requires a result. These
# symbols map to generated LLVM adapters which call the original void ABI.
VOID_SIGNATURES = {
    "flagcxDevNetIncreaseSignalShadow": ("i8*", "i32", "i64"),
    "flagcxDevNetSignalSigIncS": ("i8*", "i8*", "i32", "i32", "i32", "i32"),
    "flagcxDevNetWaitSignalMeetShadowS": ("i8*", "i32", "i32", "i32", "i32"),
    "flagcxDevNetPutS_RSigInc": (
        "i8*",
        "i8*",
        "i32",
        "i32",
        "i8*",
        "i64",
        "i8*",
        "i64",
        "i64",
        "i32",
        "i32",
    ),
    "flagcxDevNetFlushS": ("i8*", "i32", "i32"),
}


def adapter_name(symbol):
    return "triton_void_" + symbol


def _scalar_extern(symbol, args, result, semantic, *, pure=False):
    values = [semantic.to_tensor(arg).handle for arg in args]
    builder = semantic.builder
    call = builder.create_extern_elementwise(
        "flagcx", "", symbol, values, result.to_ir(builder), pure
    )
    return tl.tensor(call, result)


@tl.core.extern
def flagcx_effect(symbol, args, _semantic=None):
    symbol = tl.core._unwrap_if_constexpr(symbol)
    if len(args) != len(VOID_SIGNATURES[symbol]):
        raise ValueError(
            f"FlagCX device ABI argument count changed for {symbol}"
        )
    _scalar_extern(adapter_name(symbol), args, tl.int32, _semantic)


@tl.core.extern
def get_net(comm, context, _semantic=None):
    return _scalar_extern(
        "flagcxDevNetGetFromCommS",
        (comm, context),
        tl.pointer_type(tl.int8, address_space=0),
        _semantic,
    )


@tl.core.extern
def thread_idx_x(_semantic=None):
    return _scalar_extern(
        "llvm.musa.read.ptx.sreg.tid.x", (), tl.int32, _semantic, pure=True
    )
