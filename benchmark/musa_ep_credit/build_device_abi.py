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

"""Compose pinned stock bitcode with signature-only LLVM extern adapters."""

import argparse
import hashlib
import os
import re
import subprocess
from pathlib import Path

from flaggems_sglang.communication.flagcx_abi import (
    VOID_SIGNATURES,
    adapter_name,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bitcode", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    source = args.bitcode
    actual_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual_sha != args.sha256:
        raise RuntimeError(f"FlagCX bitcode SHA-256 mismatch: {actual_sha}")
    bin_root = Path(os.environ.get("MUSA_LLVM_BIN", "/usr/local/musa/bin"))
    llvm = subprocess.check_output(
        [bin_root / "llvm-dis", source, "-o", "-"], text=True
    )
    headers = [
        line for line in llvm.splitlines() if line.startswith("target ")
    ]
    assert 'target triple = "mtgpu-mt-musa"' in headers
    functions = []
    for symbol, types in VOID_SIGNATURES.items():
        match = re.search(
            rf"^define [^\n]*void @{symbol}\(([^\n)]*)\)", llvm, re.M
        )
        if match is None:
            raise RuntimeError(f"missing stock FlagCX void function {symbol}")
        actual = tuple(arg.strip().split()[0] for arg in match[1].split(","))
        if actual != types:
            raise RuntimeError(f"{symbol} expected {types}, found {actual}")
        parameters = ", ".join(f"{arg} %a{i}" for i, arg in enumerate(types))
        proto = ", ".join(types)
        adapter = adapter_name(symbol)
        functions.extend(
            (
                f"declare void @{symbol}({proto})",
                f"define protected i32 @{adapter}({parameters}) "
                "alwaysinline {",
                f"  call void @{symbol}({parameters})",
                "  ret i32 0",
                "}",
            )
        )
    out = Path("void-adapters.ll")
    out.write_text("\n".join(headers + [""] + functions) + "\n")
    adapter_bc = "void-adapters.bc"
    subprocess.run([bin_root / "llvm-as", out, "-o", adapter_bc], check=True)
    subprocess.run(
        [
            bin_root / "llvm-link",
            source,
            adapter_bc,
            "-o",
            "flagcx-direct-abi.bc",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
