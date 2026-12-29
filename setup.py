"""Shim đóng gói chuẩn PEP 621 — phiên bản và cấu hình được đọc động duy nhất từ pyproject.toml."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional


def _doc_phien_ban_tu_pyproject(duong_dan: Optional[Path] = None) -> str:
    """Đọc động chuỗi version từ pyproject.toml (ưu tiên tomllib, fallback regex)."""
    pyproject = duong_dan or (Path(__file__).resolve().parent / "pyproject.toml")
    raw_text = pyproject.read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+

        data = tomllib.loads(raw_text)
        version = str(data.get("project", {}).get("version", "")).strip()
        if version:
            return version
    except Exception:
        pass

    match = re.search(
        r"(?ms)^\[project\]\s.*?^version\s*=\s*[\"']([^\"']+)[\"']",
        raw_text,
    )
    if not match:
        raise RuntimeError(f"Không tìm thấy [project].version trong {pyproject}")
    return match.group(1).strip()


if __name__ == "__main__":
    from setuptools import setup

    setup(version=_doc_phien_ban_tu_pyproject())
