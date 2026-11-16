"""Wczytywanie roznych formatow do tekstu: PDF, DOCX, XLSX, CSV, TXT, MD."""
from pathlib import Path

import pymupdf4llm

SUPPORTED = {".pdf", ".docx", ".xlsx", ".xls", ".csv", ".tsv", ".txt", ".md"}


def docx_to_md(path):
    from docx import Document as Docx
    doc = Docx(str(path))
    out = []
    for p in doc.paragraphs:
        t = p.text.strip()
        if not t:
            continue
        style = (p.style.name or "").lower()
        if style.startswith("heading"):
            level = "".join(c for c in style if c.isdigit()) or "1"
            out.append("#" * min(int(level) + 1, 6) + " " + t)
        else:
            out.append(t)
    for i, table in enumerate(doc.tables, 1):
        out.append(f"\n### Tabela {i}")
        for row in table.rows:
            out.append("| " + " | ".join(c.text.strip() for c in row.cells) + " |")
    return "\n\n".join(out)


def sheet_to_md(path, max_rows=300):
    import pandas as pd
    out = []
    if path.suffix.lower() in (".csv", ".tsv"):
        sep = "\t" if path.suffix.lower() == ".tsv" else None
        frames = {"dane": pd.read_csv(path, sep=sep, engine="python")}
    else:
        frames = pd.read_excel(path, sheet_name=None)
    for name, df in frames.items():
        out.append(f"## Arkusz: {name}")
        out.append(f"Wymiary: {df.shape[0]} wierszy x {df.shape[1]} kolumn")
        out.append("Kolumny: " + ", ".join(str(c) for c in df.columns))
        num = df.select_dtypes("number")
        if not num.empty:
            out.append("\n### Statystyki kolumn liczbowych\n" + num.describe().to_markdown())
        out.append("\n### Dane\n" + df.head(max_rows).to_markdown(index=False))
        if len(df) > max_rows:
            out.append(f"(pokazano {max_rows} of {len(df)} wierszy)")
    return "\n\n".join(out)


def to_markdown(path):
    """Dowolny obslugiwany plik -> tekst w Markdown."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return pymupdf4llm.to_markdown(str(path))
    if ext == ".docx":
        return docx_to_md(path)
    if ext in (".xlsx", ".xls", ".csv", ".tsv"):
        return sheet_to_md(path)
    if ext in (".txt", ".md"):
        return path.read_text(encoding="utf-8", errors="replace")
    raise ValueError(f"Nieobsługiwany format: {ext}")