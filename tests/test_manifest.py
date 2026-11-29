from pathlib import Path

import pytest

from afriflood.data.manifest import validate_manifest


def test_project_manifest_has_expected_sources() -> None:
    manifest_path = Path(__file__).parents[1] / "configs/data/sources.yaml"
    result = validate_manifest(manifest_path)
    assert result["study_area"] == "Africa"
    assert "cameroon_local_validation" in result["source_ids"]
    assert result["source_count"] >= 10


def test_manifest_rejects_duplicate_ids(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        """sources:
  - id: one
    provider: p
    role: r
    access: a
    access_method: m
    license_status: l
    version_note: v
  - id: one
    provider: p
    role: r
    access: a
    access_method: m
    license_status: l
    version_note: v
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate source id"):
        validate_manifest(manifest)
