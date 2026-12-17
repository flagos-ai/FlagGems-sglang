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


"""Request-token cache index assignment."""


import pytest
import torch

import flaggems_sglang
from baseline.write_cache_indices import SHAPES, make_inputs
from flaggems_sglang.ops.write_cache_indices import (
    write_cache_indices as golden,
)
from flaggems_sglang.reference import get_reference


@pytest.mark.write_cache_indices
@pytest.mark.parametrize("shape", SHAPES, ids=[shape[0] for shape in SHAPES])
@pytest.mark.parametrize("version", ("golden", "v0", "v1", "v2"))
def test_write_cache_indices(shape, version, monkeypatch):
    args, expected = make_inputs(shape, flaggems_sglang.device)
    before = [value.clone() for value in args[:9]] + [
        value.clone() for value in args[9]
    ]
    monkeypatch.setenv(
        "GET_FLAGGEMS_VERSION", "v0" if version == "golden" else version
    )
    operation = (
        golden
        if version == "golden"
        else flaggems_sglang.get_op("write_cache_indices")
    )
    assert operation(*args) is None
    torch.testing.assert_close(
        args[-1].req_to_token.cpu(), expected, rtol=0, atol=0
    )

    for original, current in zip(before, list(args[:9]) + args[9]):
        torch.testing.assert_close(current, original, rtol=0, atol=0)
    args[-1].req_to_token.fill_(-123)
    get_reference("write_cache_indices")(*args)
    torch.testing.assert_close(
        args[-1].req_to_token.cpu(), expected, rtol=0, atol=0
    )


@pytest.mark.write_cache_indices
@pytest.mark.parametrize("version", ("v0", "v1", "v2"))
def test_write_cache_indices_changed_lengths(version, monkeypatch):
    """An existing CPU metadata tensor may describe a different next call."""
    args, _ = make_inputs(SHAPES[1], flaggems_sglang.device)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    operation = flaggems_sglang.get_op("write_cache_indices")
    operation(*args)

    args[4][0] -= 1
    args[6][0] -= 1
    args[3].copy_(args[4])
    args[5].copy_(args[6])
    args[9][0] = args[9][0][:-1]
    args[-1].req_to_token.fill_(-123)
    get_reference("write_cache_indices")(*args)
    expected = args[-1].req_to_token.cpu().clone()
    args[-1].req_to_token.fill_(-123)
    operation(*args)
    torch.testing.assert_close(
        args[-1].req_to_token.cpu(), expected, rtol=0, atol=0
    )
