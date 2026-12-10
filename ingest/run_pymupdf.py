#!/usr/bin/env python3
"""PDF -> Markdown przez PyMuPDF (szybki parser bez modeli AI)."""
from pathlib import Path
import pymupdf4llm

RAW = Path.home() / "labai" / "data" / "raw"
OUT = Path.home() / "labai" / "data" / "parsed"
OUT.mkdir(parents=True, exist_ok=True)

pdfs = sorted(RAW.glob("*.pdf"))
if not pdfs:
    raise SystemExit(f"Brak plikow PDF w {RAW}")

for pdf in pdfs:
    print(f"==> {pdf.name}")
    md = pymupdf4llm.to_markdown(str(pdf))
    (OUT / f"{pdf.stem}.md").write_text(md, encoding="utf-8")
    print(f"    zapisano {len(md):,} znakow")

print(f"Gotowe: {len(pdfs)} plikow w {OUT}")
