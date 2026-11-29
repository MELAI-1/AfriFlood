"""Validate the source manifest's basic provenance contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

REQUIRED_FIELDS = {
    "id",
    "provider",
    "role",
    "access",
    "access_method",
    "license_status",
    "version_note",
}


def validate_manifest(path: Path) -> dict[str, Any]:
    """Load and validate a source manifest, raising ValueError on malformed input."""
    with path.open(encoding="utf-8") as handle:
        manifest = yaml.safe_load(handle)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("sources"), list):
        raise ValueError("manifest must contain a sources list")
    if not manifest["sources"]:
        raise ValueError("manifest sources list must not be empty")

    seen: set[str] = set()
    for index, source in enumerate(manifest["sources"]):
        if not isinstance(source, dict):
            raise ValueError(f"source at index {index} must be a mapping")
        missing = REQUIRED_FIELDS - source.keys()
        if missing:
            raise ValueError(f"source at index {index} is missing: {sorted(missing)}")
        source_id = source["id"]
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError(f"source at index {index} has an invalid id")
        if source_id in seen:
            raise ValueError(f"duplicate source id: {source_id}")
        seen.add(source_id)

    return {
        "schema_version": manifest.get("schema_version"),
        "study_area": manifest.get("study_area"),
        "source_count": len(manifest["sources"]),
        "source_ids": sorted(seen),
        "note": "Metadata validation only; no data or license terms were downloaded.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = validate_manifest(args.manifest)
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
