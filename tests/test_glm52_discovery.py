# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise module selection before importing any optional kernel code."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from flaggems_sglang.runtime import op_registrar


class TestProfileDiscovery(unittest.TestCase):
    def discover(self, selection):
        modules = [
            SimpleNamespace(name=name, ispkg=False)
            for name in (
                "ordinary",
                "glm52_router_mm",
                "glm52_grouped_projection",
                "glm52_grouped_gemm",
            )
        ]
        loaded = []

        def load(name):
            if name == "ops":
                return SimpleNamespace(__path__=["ops"])
            if name.endswith(("glm52_router_mm", "glm52_grouped_projection")):
                raise ImportError("FlagTree extension unavailable")
            loaded.append(name)
            return SimpleNamespace()

        with patch.dict(os.environ, {"FLAGGEMS_SGLANG_OP_MODULES": selection}):
            with patch.object(op_registrar, "DeviceDetector", return_value=None):
                registrar = op_registrar.OpRegistrar("ops")
        with patch.object(op_registrar.pkgutil, "iter_modules", return_value=modules):
            with patch.object(op_registrar.importlib, "import_module", side_effect=load):
                registrar._collect_generic()
        return loaded

    def test_default_discovery_avoids_profile_dependencies(self):
        self.assertEqual(self.discover(""), ["ops.ordinary"])

    def test_selected_modules_remain_available(self):
        self.assertEqual(
            self.discover("ordinary, glm52_grouped_gemm"),
            ["ops.ordinary", "ops.glm52_grouped_gemm"],
        )

    def test_unrelated_profile(self):
        self.assertEqual(self.discover("ordinary"), ["ops.ordinary"])


if __name__ == "__main__":
    unittest.main()
