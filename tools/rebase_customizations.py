"""Rebase local integration customizations onto a newer upstream release."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

CUSTOMIZED_FILES = (
    "config_flow.py",
    "const.py",
    "conversation.py",
    "manifest.json",
    "normalization.py",
)


def _merge_text(base: str, customized: str, upstream: str, filename: str) -> str:
    """Apply customization changes to upstream using a three-way Git merge."""
    with tempfile.TemporaryDirectory(prefix="assist-canonicalizer-merge-") as temp_dir:
        temp = Path(temp_dir)
        upstream_path = temp / "upstream"
        customized_path = temp / "customized"
        base_path = temp / "base"
        upstream_path.write_text(upstream, encoding="utf-8")
        customized_path.write_text(customized, encoding="utf-8")
        base_path.write_text(base, encoding="utf-8")
        result = subprocess.run(
            [
                "git",
                "merge-file",
                "--stdout",
                str(upstream_path),
                str(base_path),
                str(customized_path),
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    if result.returncode == 1:
        raise RuntimeError(
            f"Upstream/customization conflict in {filename}; refusing to overwrite either side.\n"
            f"{result.stdout}"
        )
    if result.returncode != 0:
        raise RuntimeError(
            f"git merge-file failed for {filename}: {result.stderr.strip()}"
        )
    return result.stdout


def _replace_manifest_version(content: str, version: str) -> str:
    """Replace only the manifest version while preserving upstream formatting."""
    updated, count = re.subn(
        r'("version"\s*:\s*")[^"]+(")',
        lambda match: f"{match.group(1)}{version}{match.group(2)}",
        content,
        count=1,
    )
    if count != 1:
        raise RuntimeError("Unable to locate exactly one manifest version field")
    return updated


def rebase_customizations(
    upstream_dir: Path, customized_dir: Path, base_dir: Path
) -> None:
    """Merge every tracked customization before writing any result."""
    merged: dict[str, str] = {}
    for filename in CUSTOMIZED_FILES:
        base_path = base_dir / filename
        customized_path = customized_dir / filename
        upstream_path = upstream_dir / filename
        for path in (base_path, customized_path, upstream_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required rebase input is missing: {path}")

        base_text = base_path.read_text(encoding="utf-8")
        customized_text = customized_path.read_text(encoding="utf-8")
        upstream_text = upstream_path.read_text(encoding="utf-8")

        version_suffix: str | None = None
        upstream_version: str | None = None
        if filename == "manifest.json":
            base_data = json.loads(base_text)
            customized_data = json.loads(customized_text)
            upstream_data = json.loads(upstream_text)
            upstream_version = str(upstream_data["version"])
            base_version = str(base_data["version"])
            customized_version = str(customized_data["version"])
            if not customized_version.startswith(base_version):
                raise RuntimeError(
                    "Customized manifest version must extend the current upstream merge base "
                    f"version {base_version!r}; got {customized_version!r}"
                )
            version_suffix = customized_version[len(base_version) :]
            if not version_suffix:
                raise RuntimeError("Customized manifest version suffix is missing")
            customized_text = _replace_manifest_version(customized_text, base_version)

        merged_text = _merge_text(base_text, customized_text, upstream_text, filename)
        if filename == "manifest.json":
            assert version_suffix is not None
            assert upstream_version is not None
            merged_text = _replace_manifest_version(
                merged_text, upstream_version + version_suffix
            )
            json.loads(merged_text)
        merged[filename] = merged_text

    # Do not partially update the integration if any file conflicts.
    for filename, content in merged.items():
        (upstream_dir / filename).write_text(content, encoding="utf-8")


def main() -> None:
    """Run the three-way customization rebase from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-dir", type=Path, required=True)
    parser.add_argument("--custom-dir", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, required=True)
    args = parser.parse_args()
    rebase_customizations(args.upstream_dir, args.custom_dir, args.base_dir)


if __name__ == "__main__":
    main()
