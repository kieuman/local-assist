"""Tests for safe three-way rebasing of local integration customizations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.rebase_customizations import _merge_text, rebase_customizations


def test_three_way_merge_preserves_non_overlapping_upstream_and_local_changes() -> None:
    """Preserve independent edits from upstream and the local fork."""
    base = "first\nmiddle\nlast\n"
    customized = "first\nmiddle\nlocal\nlast\n"
    upstream = "upstream-first\nmiddle\nlast\n"

    merged = _merge_text(base, customized, upstream, "example.py")

    assert merged == "upstream-first\nmiddle\nlocal\nlast\n"


def test_three_way_merge_rejects_overlapping_changes() -> None:
    """Reject overlapping edits instead of silently choosing one side."""
    base = "first\nshared\nlast\n"
    customized = "first\nlocal\nlast\n"
    upstream = "first\nupstream\nlast\n"

    with pytest.raises(RuntimeError, match=r"conflict in example\.py"):
        _merge_text(base, customized, upstream, "example.py")


def test_rebase_keeps_custom_search_agent_version_suffix(tmp_path: Path) -> None:
    """Advance the upstream version while retaining the local suffix."""
    base_dir = tmp_path / "base"
    custom_dir = tmp_path / "custom"
    upstream_dir = tmp_path / "upstream"
    for directory in (base_dir, custom_dir, upstream_dir):
        directory.mkdir()

    filenames = ("config_flow.py", "const.py", "conversation.py", "normalization.py")
    for filename in filenames:
        (base_dir / filename).write_text("first\nmiddle\nlast\n", encoding="utf-8")
        (custom_dir / filename).write_text(
            "first\nmiddle\nlocal-customization\nlast\n", encoding="utf-8"
        )
        (upstream_dir / filename).write_text(
            "upstream-first\nmiddle\nlast\n", encoding="utf-8"
        )

    base_manifest = {"version": "1.17.0", "domain": "assist_canonicalizer"}
    custom_manifest = {"version": "1.17.0.2", "domain": "assist_canonicalizer"}
    upstream_manifest = {"version": "1.18.0", "domain": "assist_canonicalizer"}
    (base_dir / "manifest.json").write_text(
        json.dumps(base_manifest, indent=2) + "\n", encoding="utf-8"
    )
    (custom_dir / "manifest.json").write_text(
        json.dumps(custom_manifest, indent=2) + "\n", encoding="utf-8"
    )
    (upstream_dir / "manifest.json").write_text(
        json.dumps(upstream_manifest, indent=2) + "\n", encoding="utf-8"
    )

    rebase_customizations(upstream_dir, custom_dir, base_dir)

    for filename in filenames:
        content = (upstream_dir / filename).read_text(encoding="utf-8")
        assert "local-customization" in content
        assert "upstream-update" in content

    manifest = json.loads((upstream_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "1.18.0.2"


def test_rebase_does_not_write_partial_results_on_conflict(tmp_path: Path) -> None:
    """Leave every upstream file untouched when any customization conflicts."""
    base_dir = tmp_path / "base"
    custom_dir = tmp_path / "custom"
    upstream_dir = tmp_path / "upstream"
    for directory in (base_dir, custom_dir, upstream_dir):
        directory.mkdir()

    for filename in (
        "config_flow.py",
        "const.py",
        "conversation.py",
        "manifest.json",
        "normalization.py",
    ):
        base = "base\n"
        custom = "custom\n"
        upstream = "upstream\n"
        if filename == "manifest.json":
            base = json.dumps({"version": "1.17.0"})
            custom = json.dumps({"version": "1.17.0.2"})
            upstream = json.dumps({"version": "1.17.0"})
        (base_dir / filename).write_text(base, encoding="utf-8")
        (custom_dir / filename).write_text(custom, encoding="utf-8")
        (upstream_dir / filename).write_text(upstream, encoding="utf-8")

    before = {p.name: p.read_text(encoding="utf-8") for p in upstream_dir.iterdir()}
    with pytest.raises(RuntimeError, match="conflict"):
        rebase_customizations(upstream_dir, custom_dir, base_dir)
    after = {p.name: p.read_text(encoding="utf-8") for p in upstream_dir.iterdir()}
    assert after == before
