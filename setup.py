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

"""Build-time package configuration for FlagGems-sglang.

This shim installs the shared support modules for the operator correctness
and benchmark suites in the same wheel as ``flaggems_sglang`` without moving
them on disk:

  tests/     -> flaggems_sglang_tests
  benchmark/ -> flaggems_sglang_benchmark
  baseline/  -> flaggems_sglang_benchmark._baseline

The operator test files (``test_*.py``) under ``tests/`` and ``benchmark/``
are intentionally not installed; they remain in the source repository.  The
installed packages carry the harness (conftest, performance utilities, shape
data and shared baseline) so tools and benchmarks can import them after
installation.  No package data is declared here: the existing
``[tool.setuptools.package-data]`` table in ``pyproject.toml`` owns those
files.  ``tests/core`` holds repository-internal meta tests that inspect the
source tree and is intentionally not installed.

All project metadata lives in ``pyproject.toml``.  This file only sets
``package_dir`` and ``packages``, fields PEP 621 does not express; non-Python
suite data is declared under ``[tool.setuptools.package-data]``.
"""

from pathlib import Path

from setuptools import find_namespace_packages, find_packages, setup
from setuptools.command.build_py import build_py as _build_py

SUITES = (
    ("tests", "flaggems_sglang_tests", ()),
    ("benchmark", "flaggems_sglang_benchmark", ("_baseline",)),
    ("baseline", "flaggems_sglang_benchmark._baseline", ()),
)

SUITE_PACKAGES = (
    "flaggems_sglang_tests",
    "flaggems_sglang_benchmark",
)


class build_py(_build_py):
    """Keep operator test modules out of the installed suite packages."""

    def find_package_modules(self, package, package_dir):
        modules = super().find_package_modules(package, package_dir)
        if any(
            package == root or package.startswith(root + ".")
            for root in SUITE_PACKAGES
        ):
            modules = [
                module
                for module in modules
                if not module[1].startswith("test_")
            ]
        return modules


def _subpackages(root, prefix, excluded):
    """Yield ``(package_dir, package)`` pairs for regular subpackages.

    Only directories carrying ``__init__.py`` become packages, matching
    :func:`setuptools.find_packages`.  ``tests/core`` is deliberately not a
    package: it contains repository-internal tests that require the source
    tree and must not be installed.
    """
    yield {prefix: str(root)}, [prefix]
    for subpackage in find_packages(root):
        if subpackage in excluded:
            continue
        yield (
            {f"{prefix}.{subpackage}": str(root / subpackage)},
            [f"{prefix}.{subpackage}"],
        )


def _suite_configuration():
    package_dir = {"": "src"}
    # Match pyproject's package discovery: vendor reference directories
    # (``_ascend``/``_enflame``) are namespace packages without __init__.py
    # and still must ship their modules.
    packages = list(find_namespace_packages("src"))
    for root, prefix, excluded in SUITES:
        if prefix == "flaggems_sglang_benchmark._baseline":
            # ``benchmark/_baseline`` is a source-tree shim for this real
            # package.  Map it to the repository's baseline/ directory so the
            # shared workload modules ship once, under the benchmark suite.
            package_dir[prefix] = "baseline"
            packages.append(prefix)
            continue
        for directories, names in _subpackages(Path(root), prefix, excluded):
            package_dir.update(directories)
            packages.extend(names)
    return package_dir, packages


_package_dir, _packages = _suite_configuration()

setup(
    package_dir=_package_dir,
    packages=_packages,
    cmdclass={"build_py": build_py},
)
