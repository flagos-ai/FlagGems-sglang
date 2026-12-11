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

"""Compile the normal jit entry for MP31 and retain the generated device IR."""

from pathlib import Path

import triton
from direct_packet import direct_packet
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def main():
    warp = backends["mthreads"].driver.get_current_target.__globals__[
        "_warp_size_for_musa_arch"
    ](31)
    source = ASTSource(
        fn=direct_packet,
        signature={
            "Comm": "*i8",
            "SendMem": "*i8",
            "ReceiveMem": "*i8",
            "Send": "*u8",
            "Frame": "*i32",
            "Status": "*i32",
            "Peer": "i32",
            "Rank": "constexpr",
            "Capacity": "constexpr",
            "Threads": "constexpr",
        },
        constexprs={"Rank": 0, "Capacity": 4096, "Threads": 256},
    )
    bitcode = str(Path("flagcx-direct-abi.bc").resolve())
    result = triton.compile(
        source,
        target=GPUTarget("musa", 31, warp),
        options={"num_warps": 4, "extern_libs": {"flagcx": bitcode}},
    )
    for name, data in result.asm.items():
        path = Path(f"direct_packet.{name}")
        if isinstance(data, bytes):
            path.write_bytes(data)
        elif isinstance(data, str):
            path.write_text(data)
    print("OFFLINE_COMPILED", triton.__version__, list(result.asm))


if __name__ == "__main__":
    main()
