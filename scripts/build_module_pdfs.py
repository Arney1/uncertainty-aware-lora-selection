#!/usr/bin/env python3
"""Split the portfolio into paged Quarkdown sources and export one PDF per module."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORTFOLIO = ROOT / "docs" / "research-portfolio.md"
SOURCE_DIR = ROOT / "docs" / "module-sources"
PDF_DIR = ROOT / "docs" / "module-pdfs"
CHROME = Path("/usr/bin/chromium")


def main() -> int:
    text = PORTFOLIO.read_text(encoding="utf-8")
    heading = re.compile(r"^## (Lembar Kerja Modul (\d{2}):|Modul 15 \(Tambahan\):).*?$", re.MULTILINE)
    matches = list(heading.finditer(text))
    modules = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        number = 15 if match.group(1).startswith("Modul 15") else int(match.group(2))
        body = text[match.start():end].strip()
        title = re.sub(r"^## ", "", body.splitlines()[0]).strip()
        modules.append((number, title, body))
    expected = list(range(1, 16))
    found = [number for number, _title, _body in modules]
    if found != expected:
        raise RuntimeError(f"Expected modules {expected}; found {found}")

    for number, title, body in modules:
        source = SOURCE_DIR / f"modul-{number:02d}.qd"
        source.write_text(
            ".doctype {paged}\n"
            f".docname {{Portofolio {title}}}\n"
            ".doclang {Indonesian}\n"
            ".theme {paperwhite} layout:{latex}\n"
            ".font size:{10pt}\n\n"
            f"# Portofolio Praktikum — Modul {number:02d}\n\n"
            f"{body}\n",
            encoding="utf-8",
        )
        command = [
            "quarkdown", "compile", str(source),
            "--render=html", "--pdf", "--chrome-path", str(CHROME),
            "--out", str(PDF_DIR), "--out-name", f"Modul-{number:02d}",
            "--timeout", "90",
        ]
        result = subprocess.run(command, cwd=ROOT, check=False, text=True)
        if result.returncode:
            raise subprocess.CalledProcessError(result.returncode, command)
        print(f"Exported Modul {number:02d}: {PDF_DIR / f'Modul-{number:02d}.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
