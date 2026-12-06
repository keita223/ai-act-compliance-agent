"""Tests for downloading and saving the AI Act sources (no network access)."""

from pathlib import Path

from ai_act_agent.download import save_source, sha256_hex

EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_sha256_hex_of_empty_content() -> None:
    assert sha256_hex(b"") == EMPTY_SHA256


def test_save_source_writes_exact_bytes(tmp_path: Path) -> None:
    content = b"<html>Article 5</html>"

    save_source("sample", "https://example.com", content, tmp_path)

    assert (tmp_path / "sample.html").read_bytes() == content


def test_save_source_returns_manifest_entry(tmp_path: Path) -> None:
    content = b"<html>Article 5</html>"

    entry = save_source("sample", "https://example.com", content, tmp_path)

    assert entry["file"] == "sample.html"
    assert entry["url"] == "https://example.com"
    assert entry["sha256"] == sha256_hex(content)
    assert set(entry) == {"file", "url", "sha256", "downloaded_at"}


def test_save_source_creates_missing_folder(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"

    save_source("sample", "https://example.com", b"x", raw_dir)

    assert (raw_dir / "sample.html").exists()
