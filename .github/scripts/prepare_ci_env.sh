#!/usr/bin/env bash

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

# Prepare a GitHub CI environment for FlagGems-sglang, using uv.
#
# Assumes a Python interpreter is already on PATH — in CI that comes from the
# actions/setup-python step, or from the base image on a self-hosted
# accelerator runner. This script does not install an interpreter itself.
# Everything else it builds, in order:
#
#   1. uv
#   2. a virtual environment, based on that interpreter
#   3. torch (pinned, from the PyTorch CUDA wheel index)
#   4. build tools
#   5. FlagGems-sglang itself, plus its test dependencies
#   6. sglang
#   7. triton_kernels
#   8. verification
#
# torch is installed here, not inherited. Earlier revisions layered the
# environment on top of whichever torch the runner happened to have, and
# located it by walking the filesystem for an interpreter that owned one.
# That produced environments whose torch build nobody declared: a CPU-only
# `torch-fl-cuda-build` left behind in /tmp/tf was picked up in preference to a
# working wheel, and the only symptom was `AssertionError: Torch not compiled
# with CUDA enabled` at import time, far from the cause. Pinning one exact
# CUDA wheel makes the runtime a property of this repo rather than of the
# runner. Set INSTALL_TORCH=0 to go back to inheriting the runner's build.
#
# Usage:
#   .github/scripts/prepare_ci_env.sh
#
# Environment:
#   PYTHON_BIN             interpreter to build the environment from
#                          (default: python, then python3, then whichever
#                          interpreter on this machine owns a torch install).
#                          May be a space-separated list of candidates, in
#                          which case the first one that can `import torch`
#                          wins. Only consulted when INSTALL_TORCH=0.
#   INSTALL_TORCH          1 (default) install TORCH_VERSION from the PyTorch
#                          CUDA index, 0 to inherit whatever torch the runner
#                          provides instead
#   TORCH_VERSION          exact torch version to install, e.g. "2.13.0+cu130"
#   TORCH_INDEX_URL        wheel index to install it from
#                          (default: https://download.pytorch.org/whl/cu130)
#   TORCH_SEARCH           1 to search the filesystem for the interpreter
#                          owning torch when none on PATH has it, 0 to skip
#                          the search. Only used with INSTALL_TORCH=0.
#   TORCH_SEARCH_ROOTS     space-separated directories to search, in order
#                          (default: the common locations, then / as a
#                          catch-all). Only used with INSTALL_TORCH=0.
#   TORCH_SEARCH_DEPTH     find -maxdepth for that search, relative to each
#                          root (default: 8; the catch-all / gets 4 more,
#                          since it starts higher up)
#   TORCH_SEARCH_TIMEOUT   seconds allowed per root (default: 120)
#   UV_VERSION             uv version to install when uv is absent
#   VENV_PATH              venv to create and install into (default:
#                          ~/.cache/flaggems-sglang-ci/venv), or "none" to
#                          install into PYTHON_BIN directly
#   VENV_SYSTEM_SITE_PACKAGES  1 (default) let the venv see the base
#                          interpreter's packages, 0 to isolate it
#   VENV_REUSE             1 (default) reuse an existing venv when its base
#                          interpreter still matches, 0 to always rebuild
#   INSTALL_PROJECT        1 (default) / 0 to skip installing this repo
#   EDITABLE_INSTALL       1 (default) editable install of this repo, 0 regular
#   INSTALL_SGLANG         1 (default) / 0 to skip sglang
#   SGLANG_VERSION         sglang version to install
#   SGLANG_INSTALL_DEPS    1 (default) install filtered deps, 0 skip them
#   SGLANG_EXTRA_EXCLUDES  extra space-separated package names to exclude
#   INSTALL_TRITON_KERNELS 1 (default) / 0 to skip triton_kernels
#   TRITON_KERNELS_REF     Triton git ref for triton_kernels
#   TRITON_REPO            Triton git repository URL
#   TRITON_KERNELS_DEPS    0 (default) install with --no-deps, 1 resolve deps
#   REQUIRE_PROJECT        1 (default) require `import flaggems_sglang`
#   REQUIRE_TORCH          1 to require torch, 0 (default) to only report it
#   COLLECT_TESTS          1 (default) run `pytest --collect-only` smoke check
#   PRUNE_UV_CACHE         1 (default) run `uv cache prune --ci` at the end;
#                          set to 0 where the cache stays on the runner
#   UV_CACHE_DIR           uv's cache location, honoured by uv as usual
#   UV_INDEX / PIP_INDEX_URL  honoured by uv as usual

set -euo pipefail

# ── Output helpers ───────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m'

ok()   { printf ' %b[OK]%b\n' "${GREEN}" "${NC}"; }
fail() { printf ' %b[FAILED]%b\n' "${RED}" "${NC}"; exit 1; }
warn() { printf '%b[WARN]%b %s\n' "${YELLOW}" "${NC}" "$1"; }
step() { printf "\n%s\n" "== $1 =="; }
done_banner() { printf '\n%b%s%b\n' "${GREEN}" "$1" "${NC}"; }

# ── uv behaviour ─────────────────────────────────────────────
# Force uv to copy files into the environment instead of hardlinking from the
# cache. In CI the uv cache and the environment often live on different
# filesystems, where hardlinking silently falls back and can leave a
# partially-populated package (dist-info written, files missing).
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"

# uv's default HTTP timeout (30s) is too tight on flaky networks and causes
# spurious download failures.
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-120}"

UV_VERSION="${UV_VERSION:-0.11.22}"

# ── Settings ─────────────────────────────────────────────────
# Pin the runtime instead of inheriting it. The CUDA wheel index is the same
# one torch itself documents; the version has to stay exact (including the
# +cuXXX local tag) because that tag is what selects the CUDA build at all.
INSTALL_TORCH="${INSTALL_TORCH:-1}"
TORCH_VERSION="${TORCH_VERSION:-2.13.0+cu130}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"

# Default the environment to a fixed path under $HOME rather than into the
# workspace. actions/checkout runs `git clean -ffdx` before every run, and -x
# deletes ignored files, so a workspace venv is destroyed each time and has to
# be rebuilt from scratch. Under $HOME it survives on a self-hosted runner and
# the reuse path below turns the whole preparation into a near no-op.
VENV_PATH="${VENV_PATH:-${HOME}/.cache/flaggems-sglang-ci/venv}"
# Isolation is the point of the pinned install: a venv that also reads the
# base interpreter's site-packages can still import a torch from there, which
# is exactly the shadowing the pin exists to prevent. Only inherit when the
# runtime is meant to come from the runner (INSTALL_TORCH=0).
if [ "${INSTALL_TORCH}" = "1" ]; then
  VENV_SYSTEM_SITE_PACKAGES="${VENV_SYSTEM_SITE_PACKAGES:-0}"
else
  VENV_SYSTEM_SITE_PACKAGES="${VENV_SYSTEM_SITE_PACKAGES:-1}"
fi
VENV_REUSE="${VENV_REUSE:-1}"

INSTALL_PROJECT="${INSTALL_PROJECT:-1}"
EDITABLE_INSTALL="${EDITABLE_INSTALL:-1}"

INSTALL_SGLANG="${INSTALL_SGLANG:-1}"
SGLANG_VERSION="${SGLANG_VERSION:-0.5.19}"
SGLANG_INSTALL_DEPS="${SGLANG_INSTALL_DEPS:-1}"

INSTALL_TRITON_KERNELS="${INSTALL_TRITON_KERNELS:-1}"
# torch 2.13.0 requires triton==3.7.1, and triton_kernels is installed from a
# separate git ref. Keep that ref on the matching release: the compiler and
# triton_kernels are only compatible within a Triton release.
TRITON_KERNELS_REF="${TRITON_KERNELS_REF:-v3.7.1}"
TRITON_REPO="${TRITON_REPO:-https://github.com/triton-lang/triton.git}"
TRITON_KERNELS_DEPS="${TRITON_KERNELS_DEPS:-0}"
TRITON_KERNELS_URL="${TRITON_KERNELS_URL:-triton_kernels @ git+${TRITON_REPO}@${TRITON_KERNELS_REF}#subdirectory=python/triton_kernels}"

REQUIRE_PROJECT="${REQUIRE_PROJECT:-1}"
REQUIRE_TORCH="${REQUIRE_TORCH:-0}"

# Searching the filesystem is only worth its time where a missing torch is
# fatal anyway, so this follows REQUIRE_TORCH unless set explicitly. With a
# pinned install there is nothing to search for.
TORCH_SEARCH="${TORCH_SEARCH:-${REQUIRE_TORCH}}"
if [ "${INSTALL_TORCH}" = "1" ]; then
  TORCH_SEARCH="0"
fi
# The usual places a vendor image or a FlagGems checkout keeps its venv come
# first, so the common case stays cheap. The trailing / is deliberate: a
# runner is reprovisioned without reference to this repo, and when its runtime
# lands somewhere this list does not name, failing the job to learn that costs
# a red run on every branch. -xdev keeps that walk on the root filesystem, so
# network and container mounts are still skipped.
TORCH_SEARCH_ROOTS="${TORCH_SEARCH_ROOTS:-\
${HOME} /opt /usr/local /home /root /data /mnt /workspace /srv /}"
# A venv's torch sits 7 levels below the root it lives in
# (<venv>/lib/python3.X/site-packages/torch/version.py), so 8 leaves one level
# of nesting spare while keeping the walk shallow.
TORCH_SEARCH_DEPTH="${TORCH_SEARCH_DEPTH:-8}"
TORCH_SEARCH_TIMEOUT="${TORCH_SEARCH_TIMEOUT:-120}"
COLLECT_TESTS="${COLLECT_TESTS:-1}"
PRUNE_UV_CACHE="${PRUNE_UV_CACHE:-1}"

# Excluded on top of the built-in blacklist in tools/sglang_safe_deps.py.
#
# NVIDIA-only binary wheels: they fail to resolve on non-NVIDIA runners and
# the reference code path never calls into them.
#
# torch-coupled or media binaries: torchcodec is built against one exact torch
# build, and av/decord2 are only reachable through sglang's multimodal input
# path. sglang declares the latter two behind aarch64 environment markers,
# which sglang_safe_deps.py strips — without excluding them here they would be
# installed unconditionally on x86 too.
#
# kernels is excluded for a different reason than the rest: it registers an
# `egg_info.writers` entry point (kernels.lockfile:write_egg_lockfile), and
# setuptools loads every entry point in that group during *any* metadata or
# editable build in the environment. The filtered sglang set is installed with
# --no-deps, so kernels lands without kernels_data, huggingface-hub or
# tomlkit; `import kernels` then raises ModuleNotFoundError and takes every
# later source build in this environment down with it — including this repo's
# own editable install, which is why the breakage shows up in a step that has
# nothing to do with sglang. sglang only imports kernels lazily, inside the
# FlashAttention-v3 Hub loader, a path this repo never takes: it uses sglang
# purely as a source of reference implementations.
SGLANG_DEFAULT_EXCLUDES=(
  # NVIDIA-only binary wheels
  sglang-kernel
  sgl-deep-ep
  sgl-deep-gemm
  flash-attn-4
  cuda-python
  cuda-tile
  nvshmem4py-cu13
  nvidia-mathdx
  # torch-coupled / media binaries
  torchcodec
  av
  decord2
  # hooks setuptools' build; see above
  kernels
)

# ── Repository root ──────────────────────────────────────────
# Derived from this file's location so the script works no matter which
# directory CI invokes it from. ${BASH_SOURCE[0]} is reliable under bash, which
# is what the shebang and the composite action's `shell: bash` give us; it is
# empty when sourced from another shell, where dirname "" would silently
# resolve the root to "/" instead of failing. Validate the result either way.
_self="${BASH_SOURCE[0]:-$0}"
case "${_self}" in
  ""|-*|bash|sh|zsh) _self="" ;;
esac

SCRIPT_DIR=""
if [ -n "${_self}" ] && [ -f "${_self}" ]; then
  SCRIPT_DIR="$(cd "$(dirname "${_self}")" && pwd)"
fi

REPO_ROOT=""
if [ -n "${SCRIPT_DIR}" ]; then
  REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi

is_repo() {
  [ -n "$1" ] && [ -f "$1/pyproject.toml" ] && [ -d "$1/src/flaggems_sglang" ]
}

# Reject a root that lacks this repo's markers, then try the obvious
# alternatives rather than letting later steps install into the wrong tree.
if ! is_repo "${REPO_ROOT}"; then
  for _candidate in \
    "${GITHUB_WORKSPACE:-}" \
    "$(git rev-parse --show-toplevel 2>/dev/null || true)" \
    "$(pwd)"; do
    if is_repo "${_candidate}"; then
      REPO_ROOT="${_candidate}"
      break
    fi
  done
fi
unset _self _candidate

if ! is_repo "${REPO_ROOT}"; then
  echo "::error::'${REPO_ROOT}' does not look like a FlagGems-sglang checkout."
  echo "Expected pyproject.toml and src/flaggems_sglang/ there."
  exit 1
fi

# ── Python interpreter ───────────────────────────────────────
# Inside an activated venv (or after actions/setup-python) `python` is the
# right interpreter; fall back to python3 on bare systems.
#
# With INSTALL_TORCH=1 (the default) that is all this section does: the
# interpreter is chosen for its Python version, and torch comes later from the
# pinned wheel. There is deliberately no preference for whichever interpreter
# already has one — picking it is how the environment ended up on an
# undeclared build before.
#
# With INSTALL_TORCH=0 the script falls back to the runner's runtime, and then
# the interpreter that owns it matters. Where the vendor torch lives in a venv
# of its own — which is how accelerator runners commonly ship it — neither
# python nor python3 on PATH has torch, and an environment layered on top of
# nothing fails at `import torch` in every test, far from the cause. The path
# to that venv is not ours to hardcode: it is reprovisioned without reference
# to this repo, and has already moved once on h20. So locate it by what
# interpreters actually contain. In order:
#
#   1. the PYTHON_BIN candidates, if any were given
#   2. python, then python3 from PATH
#   3. a filesystem search for an interpreter that owns a torch install
#
# That first candidate with an importable torch wins.
#
# Collect the interpreters to try, in preference order. A single PYTHON_BIN
# value still behaves exactly as before.
_explicit=0
_candidates=()
if [ -n "${PYTHON_BIN:-}" ]; then
  _explicit=1
  read -r -a _candidates <<<"${PYTHON_BIN}"
else
  _candidates=(python python3)
fi

if [ "${#_candidates[@]}" -eq 0 ]; then
  echo "::error::PYTHON_BIN is set but names no interpreter."
  exit 1
fi

# Executable, and does it have torch? Keep both answers: a usable interpreter
# without torch is still the right thing to build on when nothing has one.
# With a pinned install, torch is not a selection criterion at all.
_usable=()
_with_torch=""
for _candidate in "${_candidates[@]}"; do
  command -v "${_candidate}" &>/dev/null || continue
  _usable+=("${_candidate}")
  if [ "${INSTALL_TORCH}" != "1" ] && [ -z "${_with_torch}" ] &&
     "${_candidate}" -c "import torch" >/dev/null 2>&1; then
    _with_torch="${_candidate}"
  fi
done

if [ "${_explicit}" = "1" ] && [ "${#_usable[@]}" -eq 0 ]; then
  echo "::error::none of the PYTHON_BIN candidates is an executable \
interpreter: ${PYTHON_BIN}"
  exit 1
fi

# Nothing on PATH has torch. Find the interpreter that owns one, rather than
# proceeding on an interpreter we already know cannot work. The search looks
# for torch/version.py — present in every torch install, cheap to match on
# name — and derives the interpreter from its site-packages: four levels up
# from the package is the venv root, whose bin/python is the interpreter that
# owns that torch. -xdev keeps the walk off network and container mounts, and
# each root is time-boxed, so a slow or huge filesystem costs a bounded wait
# and a warning rather than a hung job.
find_torch_python() {
  local root package prefix python depth
  for root in ${TORCH_SEARCH_ROOTS}; do
    [ -d "${root}" ] || continue
    # The depth budget is relative to the root, so the catch-all / would
    # otherwise cut off exactly the nesting it exists to reach: a venv at
    # /data/a/b/venv needs three more levels than one directly under $HOME.
    depth="${TORCH_SEARCH_DEPTH}"
    [ "${root}" = "/" ] && depth="$((TORCH_SEARCH_DEPTH + 4))"
    while IFS= read -r package; do
      [ -n "${package}" ] || continue
      # .../<prefix>/lib/python3.X/site-packages/torch/version.py
      prefix="$(cd "$(dirname "${package}")/../../../.." && pwd)" || continue
      python="${prefix}/bin/python"
      [ -x "${python}" ] || python="${prefix}/bin/python3"
      [ -x "${python}" ] || continue
      if "${python}" -c "import torch" >/dev/null 2>&1; then
        printf '%s\n' "${python}"
        return 0
      fi
    done < <(timeout "${TORCH_SEARCH_TIMEOUT}" find "${root}" -xdev \
      -maxdepth "${depth}" -path '*/torch/version.py' -print \
      2>/dev/null || true)
  done
  return 1
}

if [ -z "${_with_torch}" ] && [ "${TORCH_SEARCH}" = "1" ]; then
  if ! command -v timeout &>/dev/null; then
    warn "timeout(1) not found; skipping the search for the vendor torch"
  else
    printf "No interpreter on PATH has torch; searching %s ...\n" \
      "${TORCH_SEARCH_ROOTS}"
    if _found="$(find_torch_python)"; then
      _with_torch="${_found}"
      printf "Found torch under %s\n" "${_with_torch}"
    else
      warn "no interpreter owning a torch install found under \
${TORCH_SEARCH_ROOTS}"
    fi
    unset _found
  fi
fi

if [ -n "${_with_torch}" ]; then
  # Name the choice whenever there was one to make, so the log says which
  # runtime this environment ended up on top of.
  if [ "${_explicit}" != "1" ] || [ "${#_candidates[@]}" -gt 1 ]; then
    printf "Building on %s, which has torch.\n" "${_with_torch}"
  fi
  PYTHON_BIN="${_with_torch}"
elif [ "${#_usable[@]}" -gt 0 ]; then
  # Nothing has torch. Still build on the first usable interpreter and let the
  # REQUIRE_TORCH check below decide whether that is fatal, so the failure
  # names the missing runtime rather than a path.
  PYTHON_BIN="${_usable[0]}"
  if [ "${TORCH_SEARCH}" = "1" ]; then
    warn "building on ${PYTHON_BIN}, which has no torch; the vendor runtime \
may have moved"
  fi
else
  echo "::error::no python interpreter on PATH."
  exit 1
fi
unset _candidates _usable _with_torch _candidate _explicit
PYTHON_BIN="$(command -v "${PYTHON_BIN}" || echo "${PYTHON_BIN}")"
export PYTHON_BIN

# ── uv ───────────────────────────────────────────────────────
export PATH="${HOME}/.local/bin:${PATH}"

step "uv"
printf "Checking uv ..."
if command -v uv &>/dev/null; then
  printf " %s" "$(uv --version)"
  ok
else
  printf " not found, installing %s ...\n" "${UV_VERSION}"
  # The standalone installer is preferred; fall back to installing uv as a
  # package, which needs no network access beyond the configured index. pip
  # puts that uv next to the interpreter, which is not necessarily on PATH.
  if ! curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | sh; then
    warn "standalone uv installer failed; installing uv from the package index"
    "${PYTHON_BIN}" -m pip install --disable-pip-version-check -q \
      "uv==${UV_VERSION}" || fail
    _python_dir="$(dirname "${PYTHON_BIN}")"
    export PATH="${_python_dir}:${PATH}"
  fi
  command -v uv &>/dev/null || { printf "uv installation"; fail; }
  printf "Installed %s" "$(uv --version)"
  ok
fi
# Persist PATH for subsequent GitHub Actions steps.
if [ -n "${GITHUB_PATH:-}" ]; then
  echo "${HOME}/.local/bin" >>"${GITHUB_PATH}"
fi

# ── Virtual environment ──────────────────────────────────────
# Everything below installs into a venv of our own rather than into the
# interpreter found above. That keeps the runner's base image unmodified (it
# may well be shared between jobs) and, with INSTALL_TORCH=1, gives the pinned
# torch a site-packages of its own so no other build can shadow it.
if [ "${VENV_PATH}" != "none" ]; then
  step "Virtual environment"

  BASE_PYTHON="${PYTHON_BIN}"

  # Identify an interpreter by what a venv actually inherits from it: the
  # version it runs and the installation it points at. A venv built from a
  # different base cannot be reused — its bin/python would still run the old
  # interpreter, and `uv venv --allow-existing` happily leaves that in place,
  # producing an environment with two python versions in lib/ and packages
  # resolving from the wrong one.
  interpreter_id() {
    "$1" -c 'import sys; print(sys.version_info[0], sys.version_info[1],
                               sys.version_info[2], sys.base_prefix)' \
      2>/dev/null || true
  }

  venv_args=(--python "${BASE_PYTHON}")
  if [ "${VENV_SYSTEM_SITE_PACKAGES}" = "1" ]; then
    venv_args+=(--system-site-packages)
  fi

  BASE_ID="$(interpreter_id "${BASE_PYTHON}")"
  VENV_ID=""
  if [ -x "${VENV_PATH}/bin/python" ]; then
    VENV_ID="$(interpreter_id "${VENV_PATH}/bin/python")"
  fi

  if [ "${VENV_REUSE}" = "1" ] && [ -n "${VENV_ID}" ] &&
     [ "${VENV_ID}" = "${BASE_ID}" ]; then
    # Everything below is idempotent, so the installs degrade to version
    # checks and the whole preparation becomes a near no-op.
    printf "Reusing the environment at %s\n" "${VENV_PATH}"
    uv venv --allow-existing "${venv_args[@]}" "${VENV_PATH}" >/dev/null || fail
  else
    if [ -n "${VENV_ID}" ] && [ "${VENV_ID}" != "${BASE_ID}" ]; then
      warn "the environment at ${VENV_PATH} was built from a different \
interpreter; rebuilding it"
    fi
    printf "Creating %s from %s ...\n" "${VENV_PATH}" "${BASE_PYTHON}"
    mkdir -p "$(dirname "${VENV_PATH}")"
    # --clear rather than --allow-existing: a half-populated or mismatched
    # directory must not be inherited silently.
    uv venv --clear "${venv_args[@]}" "${VENV_PATH}" || fail
  fi

  VENV_PATH="$(cd "${VENV_PATH}" && pwd)"
  PYTHON_BIN="${VENV_PATH}/bin/python"
  export VIRTUAL_ENV="${VENV_PATH}"
  export PATH="${VENV_PATH}/bin:${PATH}"

  # Hand the environment to the remaining steps of the GitHub Actions job.
  if [ -n "${GITHUB_PATH:-}" ]; then
    echo "${VENV_PATH}/bin" >>"${GITHUB_PATH}"
  fi
  if [ -n "${GITHUB_ENV:-}" ]; then
    echo "VIRTUAL_ENV=${VENV_PATH}" >>"${GITHUB_ENV}"
  fi

  # --system-site-packages only exposes the *base installation's*
  # site-packages. When the interpreter we just based on is itself a venv —
  # which is how vendor images commonly ship torch and the compiler — that
  # resolves to the empty base behind it, and the vendor packages stay
  # invisible. Add that interpreter's own site-packages explicitly in this
  # case, through a .pth file: those paths land after the new venv's own
  # site-packages in sys.path, so anything installed here still takes
  # precedence.
  if [ "${VENV_SYSTEM_SITE_PACKAGES}" = "1" ]; then
    BASE_SITES="$(mktemp)"
    "${BASE_PYTHON}" - >"${BASE_SITES}" <<'PY' || true
import site
import sys
import sysconfig

paths = {
    sysconfig.get_paths().get("purelib", ""),
    sysconfig.get_paths().get("platlib", ""),
}
paths.update(getattr(site, "getsitepackages", lambda: [])())
if sys.prefix == sys.base_prefix:
    # Not a venv, so --system-site-packages already covers these.
    paths = set()
# One path per line, and nothing at all when there is none to inherit: the
# caller tests this output for emptiness, and a blank line in a .pth file is
# an empty sys.path entry.
for path in sorted(path for path in paths if path):
    print(path)
PY
    TARGET_SITE="$("${PYTHON_BIN}" -c \
      'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    if [ -s "${BASE_SITES}" ]; then
      cp "${BASE_SITES}" "${TARGET_SITE}/_ci_base_site_packages.pth"
      printf "Inheriting site-packages from %s:\n" "${BASE_PYTHON}"
      sed 's/^/  /' "${BASE_SITES}"
    else
      # Nothing to inherit. Drop a .pth an earlier run may have left behind:
      # a reused venv keeps it otherwise, and it would go on adding a base
      # interpreter's site-packages that is no longer the one we build on —
      # quietly shadowing this environment from a directory nobody mentions.
      rm -f "${TARGET_SITE}/_ci_base_site_packages.pth"
    fi
    rm -f "${BASE_SITES}"
  fi

  printf "Environment at %s" "${VENV_PATH}"
  ok
else
  warn "VENV_PATH=none; installing into ${PYTHON_BIN} directly"
fi

# Always target the resolved interpreter explicitly: uv refuses to install
# without either an active venv or an explicit target, and this script also
# runs outside CI against whatever interpreter is on PATH.
uv_pip() {
  uv pip "$1" --python "${PYTHON_BIN}" "${@:2}"
}

# ── Runtime-layer guard ──────────────────────────────────────
# List every installed distribution as `name==version`, including the ones a
# --system-site-packages venv only inherits.
#
# `uv pip freeze` deliberately reports the target environment alone, so inside
# such a venv the vendor torch and compiler are invisible to it — and an empty
# snapshot would turn the guard below into a no-op that passes. Walking
# importlib.metadata instead sees exactly what an import would.
all_packages() {
  "${PYTHON_BIN}" - <<'PY' 2>/dev/null || true
import importlib.metadata as md

seen = {}
for dist in md.distributions():
    name = dist.metadata["Name"]
    if not name:
        continue
    # First wins: distributions() yields sys.path order, so a package shadowed
    # in the venv reports the version that actually gets imported.
    seen.setdefault(name.lower().replace("_", "-"), dist.version)

for name, version in sorted(seen.items()):
    print(f"{name}=={version}")
PY
}

# triton_kernels is excluded on purpose — it is a separate distribution that
# happens to share the "triton" prefix.
runtime_snapshot() {
  all_packages |
    grep -iE '^(torch|torchaudio|torchvision|triton|triton-[a-z]+|flagtree)([=@ ]|$)' |
    grep -ivE '^triton[-_]kernels' |
    sort || true
}

# Write a uv excludes file holding the runtime layer out of resolution, and
# echo its path.
#
# This is the better tool than --no-deps whenever a dependency is pure Python
# and genuinely needs its own transitive deps resolved: uv resolves and
# installs normally, but drops the runtime packages from the dependency graph
# entirely, so nothing can pull a different torch or compiler in behind our
# back. What is already installed stays untouched and keeps satisfying the
# imports at runtime.
#
# A constraints file is not enough here. It only pins a version, and uv
# considers packages the environment merely inherits through
# --system-site-packages as not installed — so a constrained torch would be
# downloaded into the venv at the pinned version rather than left alone,
# shadowing the vendor build with a generic wheel.
#
# Writes into ${EXCLUDES}, which the EXIT trap below cleans up.
runtime_excludes() {
  runtime_snapshot | sed 's/==.*//' >"${EXCLUDES}" || true
}

assert_runtime_unchanged() {
  local before="$1" after="$2" what="$3"
  if ! diff -q "${before}" "${after}" >/dev/null 2>&1; then
    echo "::error::${what} modified the torch/triton runtime layer"
    diff -u "${before}" "${after}" || true
    exit 1
  fi
  printf "Runtime layer unchanged by %s" "${what}"
  ok
}

BEFORE="$(mktemp)"
AFTER="$(mktemp)"
EXCLUDES="$(mktemp)"
DEPS_FILE="$(mktemp)"
trap 'rm -f "${BEFORE}" "${AFTER}" "${EXCLUDES}" "${DEPS_FILE}"' EXIT

# ── Environment report ───────────────────────────────────────
step "Environment"
printf "Repo root: %s\n" "${REPO_ROOT}"
printf "Python:    %s (%s)\n" "$("${PYTHON_BIN}" --version)" "${PYTHON_BIN}"
printf "uv:        %s (%s)\n" "$(uv --version)" "$(command -v uv)"
printf "Index:     %s\n" "${UV_INDEX:-${PIP_INDEX_URL:-<uv default>}}"

# ── torch ────────────────────────────────────────────────────
# Installed from the PyTorch CUDA wheel index rather than taken from the
# runner. torch is a normal dependency of this project, and leaving it
# implicit meant any torch on the machine would do — including a CPU-only
# build, whose only symptom is an AssertionError at import time.
#
# The version is asserted afterwards: the +cuXXX local tag is part of the
# requested version, so a resolver that silently substituted a plain wheel
# would otherwise look identical until the first kernel launch. CUDA
# availability is checked too; it needs no GPU for the version itself, but a
# build compiled without CUDA raises exactly the failure this pin prevents.
if [ "${INSTALL_TORCH}" = "1" ]; then
  step "torch ${TORCH_VERSION}"
  # `uv pip install` is idempotent: an environment that already has the exact
  # version is audited in a few milliseconds and nothing is downloaded. The
  # pre-check below skips even the index round-trip, so a reused venv on a
  # persistent runner does no network work here at all.
  installed_torch="$("${PYTHON_BIN}" - <<'PY' 2>/dev/null || true
try:
    import torch
except Exception:
    raise SystemExit(0)
if torch.version.cuda is None:
    raise SystemExit(0)
print(torch.__version__)
PY
)"
  if [ "${installed_torch}" = "${TORCH_VERSION}" ]; then
    printf "torch %s already installed" "${TORCH_VERSION}"
    ok
  else
    if [ -n "${installed_torch}" ]; then
      printf "Replacing torch %s with %s ...\n" \
        "${installed_torch}" "${TORCH_VERSION}"
    fi
    printf "Installing torch from %s ...\n" "${TORCH_INDEX_URL}"
    # The CUDA index is the *default* index, not an extra one. uv's
    # first-index strategy only considers versions published on the first
    # index that carries a package, so making PyPI primary would hide the
    # +cu130 builds entirely. The CUDA index also mirrors the pure-Python
    # dependencies (sympy, networkx, ...) at their released versions, so no
    # secondary index is needed and pre-releases never enter the graph.
    uv_pip install -q \
      --default-index "${TORCH_INDEX_URL}" \
      "torch==${TORCH_VERSION}" \
      || fail
  fi
  printf "Verifying the installed build ..."
  if ! TORCH_CHECK="$("${PYTHON_BIN}" - "${TORCH_VERSION}" <<'PY' 2>&1
import importlib.metadata as md
import sys

import torch

expected = sys.argv[1]
installed = torch.__version__
if installed != expected:
    print(f"torch {installed} installed, expected {expected}")
    sys.exit(1)
if torch.version.cuda is None:
    print(
        f"torch {installed} has no CUDA support "
        f"(torch.version.cuda is None); the wheel build or the platform is wrong"
    )
    sys.exit(1)

try:
    triton_version = md.version("triton")
except md.PackageNotFoundError:
    triton_version = "not installed"
print(f" {installed} (cuda {torch.version.cuda}, triton {triton_version})")
PY
)"; then
    printf "\n%s\n" "${TORCH_CHECK}"
    echo "::error::the pinned torch install did not produce ${TORCH_VERSION} \
with CUDA support. Check TORCH_VERSION against the wheels published at \
${TORCH_INDEX_URL}, and that the interpreter's Python version is supported."
    fail
  fi
  printf "%s" "${TORCH_CHECK}"
  ok
else
  warn "INSTALL_TORCH=0; inheriting the runner's torch build"
fi

# Everything below layers on top of the runtime and must leave it alone, so
# the snapshot the guard compares against is taken here — after torch, not
# before. With INSTALL_TORCH=0 this is the runner's runtime; with a pinned
# install it is the wheel this script just put in place.
runtime_snapshot >"${BEFORE}"
printf "Runtime layer under the install (held constant from here on):\n"
if [ -s "${BEFORE}" ]; then
  sed 's/^/  /' "${BEFORE}"
else
  printf "  (no torch/triton packages installed)\n"
fi

# ── Build tools ──────────────────────────────────────────────
# setuptools is held at >=77 because torch 2.13.0 itself declares
# `setuptools>=77.0.3`; the old <77 cap predates that and would make torch's
# own dependency unsatisfiable.
step "Build tools"
printf "Installing build tools ..."
uv_pip install -q \
  "setuptools>=77.0.3,<82" \
  "wheel==0.45.0" \
  "scikit-build-core==0.12.2" \
  "pybind11==3.0.3" \
  "cmake>=3.20,<4" \
  "ninja==1.13.0" \
  "PyYAML==6.0.3" \
  || fail
ok

# ── Build-time entry point guard ─────────────────────────────
# setuptools loads every entry point registered in egg_info.writers,
# distutils.commands, distutils.setup_keywords and setuptools.file_finders on
# each metadata or editable build. A package in one of those groups that
# cannot be imported therefore breaks every source build in the environment,
# with a traceback that points at the project being built rather than at the
# package at fault.
#
# That is not hypothetical here: the filtered sglang set goes in with
# --no-deps, so a dependency of a dependency can land without its own imports
# satisfied. The excludes above keep the known offender (kernels) out, but a
# future sglang release can add another one, and on a persistent runner a venv
# poisoned by an earlier run is reused rather than rebuilt. Uninstall whatever
# is broken instead of letting the next build fail: these packages are
# reference-only here, so removing one costs nothing, while a wedged venv
# costs the whole job and is reused until someone clears it by hand.
#
# Run this before every source build below, and again after the installs that
# can introduce such a package.
prune_broken_build_hooks() {
  local removed
  removed="$("${PYTHON_BIN}" - <<'PY' 2>/dev/null || true
import importlib
import importlib.metadata as md

# The groups setuptools itself loads during a build.
GROUPS = {
    "egg_info.writers",
    "distutils.commands",
    "distutils.setup_keywords",
    "setuptools.file_finders",
}

broken = {}
for dist in md.distributions():
    name = dist.metadata["Name"]
    if not name:
        continue
    for entry in dist.entry_points:
        if entry.group not in GROUPS:
            continue
        module = entry.value.split(":")[0].split("=")[-1].strip()
        try:
            importlib.import_module(module)
        except ImportError as exc:
            broken[name] = f"{entry.group}:{module}: {exc}"
        except Exception:
            # Imports fine but misbehaves for another reason; setuptools only
            # needs the import to succeed, so leave it alone.
            pass
        break

for name, reason in sorted(broken.items()):
    print(f"{name}\t{reason}")
PY
)"

  [ -n "${removed}" ] || return 0

  printf "Removing packages whose setuptools build hook cannot import:\n"
  printf '%s\n' "${removed}" | sed 's/^/  /'
  # Uninstall by name; a failure here is not fatal on its own, the build that
  # follows will report the real problem.
  printf '%s\n' "${removed}" | cut -f1 | while read -r pkg; do
    [ -n "${pkg}" ] || continue
    uv_pip uninstall -q "${pkg}" >/dev/null 2>&1 ||
      warn "could not uninstall ${pkg}"
  done
}

printf "Checking build-time entry points ..."
prune_broken_build_hooks
ok

# ── FlagGems-sglang and its test dependencies ────────────────
if [ "${INSTALL_PROJECT}" = "1" ]; then
  step "FlagGems-sglang"

  # --no-deps keeps this project's generic "torch>=2.6.0" and CUDA-only
  # cupy-cuda12x requirements from replacing the vendor runtime. The test
  # dependencies this repo actually needs are installed explicitly below.
  install_target=("${REPO_ROOT}")
  if [ "${EDITABLE_INSTALL}" = "1" ]; then
    install_target=(-e "${REPO_ROOT}")
  fi

  printf "Installing flaggems_sglang (--no-deps) ..."
  uv_pip install -q --no-build-isolation --no-deps "${install_target[@]}" || fail
  ok

  # Runtime and test dependencies. These are pure Python or have a numpy-only
  # ABI requirement, and their own transitive deps must be resolved: installing
  # pytest-md-report with --no-deps, for instance, leaves pytablewriter missing
  # and its pytest11 entry point then breaks every pytest invocation. So let uv
  # resolve, and hold the runtime layer out of the graph instead.
  #
  # scipy is capped below 1.18 because 1.18 requires numpy>=2.0, which breaks
  # the torch/numpy ABI on backends whose torch was built against numpy 1.x.
  # cupy-cuda12x from the project's [test] extra is intentionally left out: it
  # is CUDA-12-only and unused by the test suite.
  runtime_excludes
  if [ -s "${EXCLUDES}" ]; then
    printf "Holding the runtime layer out of resolution:\n"
    sed 's/^/  /' "${EXCLUDES}"
  fi

  printf "Installing runtime and test dependencies ..."
  uv_pip install -q --excludes "${EXCLUDES}" \
    "packaging>=24.0" \
    "PyYAML==6.0.3" \
    "sqlalchemy>=1.4.31,<2.1" \
    "pytest>=7.1.0" \
    "pytest-md-report==0.8.0" \
    "coverage==7.13.5" \
    "distro==1.9.0" \
    "numpy>=1.26" \
    "scipy>=1.15.3,<1.18.0" \
    || fail
  ok

  runtime_snapshot >"${AFTER}"
  assert_runtime_unchanged "${BEFORE}" "${AFTER}" "the FlagGems-sglang install"
fi

# ── sglang ───────────────────────────────────────────────────
# FlagGems-sglang uses sglang only as a reference implementation source (e.g.
# sglang.srt.lora.utils.LoRABatchInfo); it never needs sglang's serving stack
# or its CUDA kernel wheels. So sglang goes in with --no-deps, and its
# dependencies are added separately from the filtered list produced by
# tools/sglang_safe_deps.py. That tool already drops the packages the FlagOS
# runtime owns (torch, triton, flashinfer, ...).
if [ "${INSTALL_SGLANG}" = "1" ]; then
  step "sglang ${SGLANG_VERSION}"

  SAFE_DEPS_TOOL="${REPO_ROOT}/tools/sglang_safe_deps.py"
  if [ ! -f "${SAFE_DEPS_TOOL}" ]; then
    echo "::error::${SAFE_DEPS_TOOL} not found."
    exit 1
  fi

  runtime_snapshot >"${BEFORE}"

  printf "Installing sglang==%s (--no-deps) ..." "${SGLANG_VERSION}"
  uv_pip install -q --no-deps "sglang==${SGLANG_VERSION}" || fail
  ok

  if [ "${SGLANG_INSTALL_DEPS}" = "1" ]; then
    exclude_args=()
    for pkg in "${SGLANG_DEFAULT_EXCLUDES[@]}" ${SGLANG_EXTRA_EXCLUDES:-}; do
      exclude_args+=(--exclude "${pkg}")
    done

    printf "Resolving filtered sglang dependencies ..."
    "${PYTHON_BIN}" "${SAFE_DEPS_TOOL}" "sglang==${SGLANG_VERSION}" \
      "${exclude_args[@]}" >"${DEPS_FILE}" || fail
    ok
    printf "Filtered dependency set (%s entries):\n" \
      "$(wc -l <"${DEPS_FILE}" | tr -d ' ')"
    sed 's/^/  /' "${DEPS_FILE}"

    if [ -s "${DEPS_FILE}" ]; then
      # --no-deps again: the filtered list is already the full set we want, and
      # resolving transitively would let a dependency-of-a-dependency pull
      # torch or a CUDA runtime wheel back in.
      printf "Installing filtered sglang dependencies ..."
      uv_pip install -q --no-deps -r "${DEPS_FILE}" || fail
      ok

      # These went in with --no-deps, so this is where an unimportable build
      # hook can appear. Catch it now rather than in whichever source build
      # runs next — here or in a later job sharing this environment.
      printf "Checking build-time entry points ..."
      prune_broken_build_hooks
      ok
    else
      warn "Filtered dependency set is empty; installing sglang alone"
    fi
  else
    warn "SGLANG_INSTALL_DEPS=0; sglang installed without its dependencies"
  fi

  runtime_snapshot >"${AFTER}"
  assert_runtime_unchanged "${BEFORE}" "${AFTER}" "the sglang install"

  printf "Checking sglang metadata ..."
  "${PYTHON_BIN}" - "${SGLANG_VERSION}" <<'PY' || fail
import importlib.metadata as md
import sys

expected = sys.argv[1]
try:
    found = md.version("sglang")
except md.PackageNotFoundError:
    print("sglang is not installed")
    sys.exit(1)

if found != expected:
    print(f"sglang version mismatch: installed {found}, expected {expected}")
    sys.exit(1)

print(f" sglang {found}")
PY
  ok

  # `import sglang` is deliberately not asserted. The filtered dependency set
  # omits sglang's CUDA kernel wheels, so deep submodules may not import on
  # every backend. FlagGems-sglang treats that as expected: references fall
  # back to their vendored implementations on ImportError (see
  # src/flaggems_sglang/reference/_lora_batch_utils.py). The verification
  # section below reports the import status without failing the job.
else
  warn "INSTALL_SGLANG=0; skipping sglang"
fi

# ── triton_kernels ───────────────────────────────────────────
if [ "${INSTALL_TRITON_KERNELS}" = "1" ]; then
  step "triton_kernels (${TRITON_KERNELS_REF})"

  if ! command -v git &>/dev/null; then
    echo "::error::git is required to install triton_kernels from a git ref."
    exit 1
  fi

  runtime_snapshot >"${BEFORE}"

  tk_args=(-q)
  if [ "${TRITON_KERNELS_DEPS}" != "1" ]; then
    tk_args+=(--no-deps)
  fi

  printf "uv pip install %s ...\n" "\"${TRITON_KERNELS_URL}\""
  uv_pip install "${tk_args[@]}" "${TRITON_KERNELS_URL}" || fail
  printf "Install finished"
  ok

  runtime_snapshot >"${AFTER}"
  assert_runtime_unchanged "${BEFORE}" "${AFTER}" "the triton_kernels install"

  # uv's exit code only tells us it wrote the dist-info; it does not catch a
  # truncated install where files listed in RECORD never landed on disk. That
  # leaves the import degraded to an empty namespace package.
  printf "Checking triton_kernels metadata ..."
  "${PYTHON_BIN}" - <<'PY' || fail
import csv
import importlib.metadata as md
import pathlib
import sys

try:
    dist = md.distribution("triton_kernels")
except md.PackageNotFoundError:
    print("triton_kernels is not installed")
    sys.exit(1)

# Parse RECORD directly rather than using dist.files: that property runs the
# entries through skip_missing_files(), so it silently drops exactly the
# missing files this check exists to find.
record = dist.read_text("RECORD")
if record is None:
    print("no RECORD in the triton_kernels dist-info")
    sys.exit(1)

base = pathlib.Path(str(dist.locate_file("")))
recorded = [row[0] for row in csv.reader(record.splitlines()) if row]
missing = [name for name in recorded if not (base / name).exists()]
if missing:
    print(f"{len(missing)} recorded file(s) missing, e.g. {missing[:5]}")
    sys.exit(1)

print(f" triton_kernels {dist.version} ({len(recorded)} files)")
PY
  ok

  # triton_kernels imports triton at module import time, which pulls in the
  # compiler and (on some vendor builds) a backend plugin. Report the import
  # result but do not fail on it: on a CPU-only style runner the compiler may
  # refuse to initialise while the package itself is installed correctly.
  printf "Importing triton_kernels ..."
  if "${PYTHON_BIN}" - <<'PY'
import triton_kernels

print(" triton_kernels module:", triton_kernels.__file__)
PY
  then
    ok
  else
    printf "\n"
    warn "import triton_kernels failed; the package is installed but its \
compiler import did not initialise on this runner"
  fi
else
  warn "INSTALL_TRITON_KERNELS=0; skipping triton_kernels"
fi

# ── Verification ─────────────────────────────────────────────
# Report what the prepared environment actually contains, and fail early on
# the things that make a whole test job pointless.
#
# Reported but not required: torch, triton, sglang, triton_kernels, GPU
# availability, pytest collection. These legitimately vary by runner; a missing
# sglang only means some references fall back to their vendored versions.
step "Environment report"

"${PYTHON_BIN}" - <<'PY'
import importlib
import importlib.metadata as md
import platform
import sys

print(f"python           {platform.python_version()} ({sys.executable})")
print(f"platform         {platform.platform()}")
print(f"machine          {platform.machine()}")
print()


def report(name, attr="__version__"):
    """Print one package's status without letting a failure propagate."""
    try:
        mod = importlib.import_module(name)
    except ImportError as exc:
        try:
            version = md.version(name)
        except md.PackageNotFoundError:
            print(f"{name:<16} not installed")
        else:
            # Installed but not importable: normal for packages whose deeper
            # submodules need vendor kernels absent on this runner.
            print(f"{name:<16} {version} (installed, import failed: {exc})")
        return
    except Exception as exc:
        # flaggems_sglang runs device detection at import time and raises when
        # no supported accelerator is present.
        print(f"{name:<16} import raised {type(exc).__name__}: {exc}")
        return

    print(f"{name:<16} {getattr(mod, attr, '(no version attribute)')}")


for pkg in ("torch", "triton", "triton_kernels", "sglang", "flaggems_sglang",
            "pytest", "numpy", "scipy"):
    report(pkg)

print()
try:
    import torch
except Exception as exc:
    print(f"torch unavailable: {type(exc).__name__}: {exc}")
else:
    print(f"torch cuda build  {torch.version.cuda}")
    try:
        available = torch.cuda.is_available()
    except Exception as exc:
        print(f"accelerator check raised {type(exc).__name__}: {exc}")
    else:
        print(f"cuda available    {available}")
        if available:
            print(f"device count      {torch.cuda.device_count()}")
            for index in range(torch.cuda.device_count()):
                print(f"  [{index}] {torch.cuda.get_device_name(index)}")
PY

step "Hard requirements"

# Run pytest rather than importing it: startup loads the pytest11 entry points,
# so this also catches a plugin whose own dependencies are missing — which
# `import pytest` happily ignores while every real invocation fails.
printf "pytest runnable ..."
if ! PYTEST_OUT="$("${PYTHON_BIN}" -m pytest --version 2>&1)"; then
  printf "\n%s\n" "${PYTEST_OUT}"
  if "${PYTHON_BIN}" -c "import pytest" >/dev/null 2>&1; then
    echo "::error::pytest is installed but cannot start. A plugin registered \
in the pytest11 entry points most likely has missing dependencies."
  else
    echo "::error::pytest is not installed. Run this script with \
INSTALL_PROJECT=1, which installs the test dependencies."
  fi
  fail
fi
ok

if [ "${REQUIRE_TORCH}" = "1" ]; then
  printf "torch importable ..."
  if ! TORCH_OUT="$("${PYTHON_BIN}" -c "import torch; print(torch.__file__)" 2>&1)"; then
    printf "\n%s\n" "${TORCH_OUT}"
    if [ "${INSTALL_TORCH}" = "1" ]; then
      echo "::error::torch ${TORCH_VERSION} was installed into ${PYTHON_BIN} \
but does not import. The install step reported success, so this is either a \
broken wheel for this platform or an uninstallable CUDA runtime dependency; \
check the torch step's output above."
    else
      # INSTALL_TORCH=0: this script does not install torch, it expects the
      # runner to provide one. So this means the environment was built on an
      # interpreter that cannot see it, and the search found none that can.
      echo "::error::torch is not importable from ${PYTHON_BIN}, and no \
interpreter owning a torch install was found under ${TORCH_SEARCH_ROOTS}. \
INSTALL_TORCH=0 makes this environment layer on top of the runner's torch \
instead of installing one. Either the runner is missing its vendor runtime, \
or that runtime lives outside those roots — widen TORCH_SEARCH_ROOTS, or name \
the interpreter through PYTHON_BIN (the action's base-python input)."
    fi
    fail
  fi
  printf " %s" "${TORCH_OUT}"
  ok
fi

if [ "${REQUIRE_PROJECT}" = "1" ]; then
  printf "flaggems_sglang importable ..."
  if ! "${PYTHON_BIN}" - <<'PY'
import flaggems_sglang

print(
    " vendor:", flaggems_sglang.vendor_name,
    "device:", flaggems_sglang.device,
)
PY
  then
    printf "\n"
    echo "::error::flaggems_sglang failed to import. It detects the vendor \
device at import time, so this usually means no supported accelerator is \
visible on this runner."
    fail
  fi
  ok
fi

if [ "${COLLECT_TESTS}" = "1" ]; then
  step "Test collection smoke check"
  COLLECT_LOG="$(mktemp)"
  trap 'rm -f "${BEFORE}" "${AFTER}" "${EXCLUDES}" "${DEPS_FILE}" "${COLLECT_LOG}"' EXIT

  # Reported, not required: collection imports every test module, and a module
  # needing an absent optional reference should not fail environment setup.
  if (cd "${REPO_ROOT}" && "${PYTHON_BIN}" -m pytest tests --collect-only -q \
        >"${COLLECT_LOG}" 2>&1); then
    tail -3 "${COLLECT_LOG}"
    printf "Collected tests"
    ok
  else
    printf "\n"
    tail -30 "${COLLECT_LOG}"
    warn "pytest collection reported problems; see the log above"
  fi
fi

# ── Cache maintenance ────────────────────────────────────────
# Shrink the cache to what is worth carrying between runs. `prune --ci` drops
# the pre-built wheels and their unzipped copies — cheap to fetch again — and
# keeps the registry metadata and anything built from source, which is the
# expensive part. Measured here: 273M down to 17M. Without it the cache grows
# every run until uploading and restoring it costs more than the downloads it
# saves.
#
# Only run this where the cache is about to be uploaded and replaced. On a
# runner that keeps its own cache directory, pruning just throws away wheels
# the next run would have reused.
if [ "${PRUNE_UV_CACHE}" = "1" ]; then
  step "uv cache"

  # `uv cache size` is still experimental and prints raw bytes behind a
  # warning, so measure with du instead.
  cache_size() {
    local dir
    dir="$(uv cache dir 2>/dev/null || true)"
    if [ -n "${dir}" ] && [ -d "${dir}" ]; then
      du -sh "${dir}" 2>/dev/null | cut -f1
    else
      printf "n/a"
    fi
  }

  printf "Size before pruning: %s\n" "$(cache_size)"
  uv cache prune --ci >/dev/null 2>&1 || warn "uv cache prune failed"
  printf "Size after pruning:  %s" "$(cache_size)"
  ok
fi

done_banner "CI environment ready"
