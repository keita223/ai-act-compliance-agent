"""Download the official AI Act texts from EUR-Lex."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx

from ai_act_agent.paths import RAW_DIR

# Official EUR-Lex HTML pages (checked on 2026-12-06)
SOURCES: dict[str, str] = {
    "ai_act_consolidated_2026-07-27": (
        "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/"
        "?uri=CELEX:02024R1689-20260727"
    ),
    "ai_act_original_2024": (
        "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=OJ:L_202401689"
    ),
}


def fetch_html(url: str, timeout: float = 30.0) -> bytes:
    """Download a page and return its raw bytes.

    Raises an error if the server does not answer with a success status.
    """
    response = httpx.get(url, timeout=timeout)
    response.raise_for_status()
    return response.content


def sha256_hex(content: bytes) -> str:
    """Return the SHA-256 fingerprint of content as 64 hex characters."""
    return hashlib.sha256(content).hexdigest()


def save_source(name: str, url: str, content: bytes, raw_dir: Path) -> dict[str, str]:
    """Write content to raw_dir/<name>.html and return its manifest entry.

    The entry has the keys "file", "url", "sha256" and "downloaded_at"
    (current UTC time in ISO 8601 format).
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    file_path = raw_dir / f"{name}.html"
    file_path.write_bytes(content)
    return {
        "file": file_path.name,
        "url": url,
        "sha256": sha256_hex(content),
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    """Download every source and write raw_dir/manifest.json."""
    manifest = []
    for name, url in SOURCES.items():
        print(f"Downloading {name}...")
        content = fetch_html(url)
        manifest.append(save_source(name, url, content, RAW_DIR))

    manifest_path = RAW_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(manifest)} files and {manifest_path}")


if __name__ == "__main__":
    main()
