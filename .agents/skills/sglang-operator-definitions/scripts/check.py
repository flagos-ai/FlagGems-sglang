# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Read-only checks for FlagGems-sglang v6.0 definitions."""
import argparse
import inspect
import json
import re
import sys
from pathlib import Path

IDENTIFIER = re.compile(r"^[A-Za-z_]\w*$")
KINDS = {
    "positional_only": inspect.Parameter.POSITIONAL_ONLY,
    "positional_or_keyword": inspect.Parameter.POSITIONAL_OR_KEYWORD,
    "var_positional": inspect.Parameter.VAR_POSITIONAL,
    "keyword_only": inspect.Parameter.KEYWORD_ONLY,
}


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key!r}")
        obj[key] = value
    return obj


def invalid_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def names(values, label):
    require(
        isinstance(values, list)
        and all(
            isinstance(v, str) and IDENTIFIER.fullmatch(v) for v in values
        ),
        f"invalid {label}",
    )
    require(len(set(values)) == len(values), f"duplicate {label}")
    return set(values)


def fields(obj, allowed, label):
    require(isinstance(obj, dict), f"expected {label} object")
    require(obj.keys() <= allowed, f"unexpected field in {label}")


def parameter(p):
    fields(
        p, {"name", "kind", "required", "default", "type_hint"}, "parameter"
    )
    require(isinstance(p.get("type_hint", ""), str), "invalid type hint")
    require(p["kind"] in KINDS, "unsupported parameter kind")
    require(p["required"] is ("default" not in p), "required/default mismatch")
    return inspect.Parameter(
        p["name"],
        KINDS[p["kind"]],
        default=p.get("default", inspect.Parameter.empty),
    )


def validate(path):
    d = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=unique,
        parse_constant=invalid_constant,
    )
    fields(
        d,
        {
            "name",
            "api_version",
            "requires_triton_kernel",
            "description",
            "parameters",
            "outputs",
            "effects",
        },
        "definition",
    )
    require(
        IDENTIFIER.fullmatch(path.stem) and d["name"] == path.stem,
        "invalid name or filename mismatch",
    )
    require(d["api_version"] == "v6.0", "unexpected api_version")
    require(
        isinstance(d["description"], str) and d["description"].strip(),
        "empty description",
    )
    require(
        isinstance(d.get("requires_triton_kernel", True), bool),
        "invalid kernel flag",
    )
    params = d["parameters"]
    require(isinstance(params, list), "invalid parameters")
    inputs = names([p["name"] for p in params], "parameters")
    inspect.Signature([parameter(p) for p in params])
    outputs = names(d["outputs"], "outputs")
    effects = d["effects"]
    fields(effects, {"mutates", "returns_alias_of"}, "effects")
    require(
        names(effects["mutates"], "mutates") <= inputs, "unknown mutated input"
    )
    aliases = effects["returns_alias_of"]
    require(
        isinstance(aliases, dict)
        and set(aliases) <= outputs
        and set(aliases.values()) <= inputs,
        "invalid output-to-input alias",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--names", type=argparse.FileType("r", encoding="utf-8")
    )
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error("definitions directory not found")
    files = sorted(args.directory.glob("*.json"))
    present = {path.stem for path in files}
    errors = 0
    for path in files:
        try:
            validate(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"{path.name}: {exc}", file=sys.stderr)
            errors += 1
    print(f"files={len(files)} invalid={errors}")
    missing = set()
    if args.names is not None:
        rows = [line.strip() for line in args.names if line.strip()]
        wanted = set(rows)
        if not wanted:
            parser.error("empty operator list")
        missing = wanted - present
        print(
            f"unique={len(wanted)} duplicates={len(rows) - len(wanted)} "
            f"present={len(wanted & present)} missing={len(missing)}"
        )
        for name in sorted(missing):
            print(name)
    elif not files:
        parser.error("no JSON files found")
    return int(bool(errors or missing))


if __name__ == "__main__":
    sys.exit(main())
