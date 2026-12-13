import os
from pathlib import Path

import pytest

from src.frontend.static_assets import (
    DEFAULT_EXPLORER_URL,
    LOCAL_EXPLORER_URL,
    explorer_embed_url,
    sync_static_directory,
)


def test_explorer_url_uses_configured_or_local_or_hosted_url():
    assert explorer_embed_url("https://example.test/graph", True) == "https://example.test/graph"
    assert explorer_embed_url("", True) == LOCAL_EXPLORER_URL
    assert explorer_embed_url("", False) == DEFAULT_EXPLORER_URL


def test_sync_static_directory_copies_missing_and_newer_files(tmp_path, monkeypatch):
    source = tmp_path / "docs"
    destination = tmp_path / "static" / "explorer"
    (source / "assets").mkdir(parents=True)
    (source / "index.html").write_text("<h1>first</h1>", encoding="utf-8")
    asset = source / "assets" / "app.js"
    asset.write_text("first", encoding="utf-8")
    (source / "ignored.tmp").write_text("temporary", encoding="utf-8")

    import src.frontend.static_assets as static_assets

    original_copy = static_assets.shutil.copy2
    copied = []

    def record_copy(source_file, destination_file):
        copied.append(Path(source_file).name)
        return original_copy(source_file, destination_file)

    monkeypatch.setattr(static_assets.shutil, "copy2", record_copy)

    assert sync_static_directory(source, destination) == destination
    assert (destination / "index.html").read_text(encoding="utf-8") == "<h1>first</h1>"
    assert not (destination / "ignored.tmp").exists()
    assert len(copied) == 2

    sync_static_directory(source, destination)
    assert len(copied) == 2

    asset.write_text("second version", encoding="utf-8")
    destination_asset = destination / "assets" / "app.js"
    newer_time = destination_asset.stat().st_mtime_ns + 2_000_000_000
    os.utime(asset, ns=(newer_time, newer_time))
    sync_static_directory(source, destination)

    assert destination_asset.read_text(encoding="utf-8") == "second version"
    assert copied == ["app.js", "index.html", "app.js"]


def test_sync_static_directory_requires_an_explorer_entry_point(tmp_path):
    source = tmp_path / "empty-docs"
    source.mkdir()

    with pytest.raises(FileNotFoundError, match="entry point is missing"):
        sync_static_directory(source, tmp_path / "static" / "explorer")
