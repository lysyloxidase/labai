"""Porzadkowanie grafu: przeliczenie zrodel, przeniesienie encji jednorazowych do podfolderu."""
import re
import shutil
from pathlib import Path

VAULT = Path.home() / "labai" / "vault"
NOTES = VAULT / "graf"
RARE = NOTES / "single"


def sources_count(txt):
    m = re.search(r"## Sources\n(.*?)(?=\n## |\Z)", txt, re.S)
    return len(re.findall(r"^- \[\[", m.group(1), re.M)) if m else 0


def links_count(txt):
    m = re.search(r"## Links\n(.*?)(?=\n## |\Z)", txt, re.S)
    return len(re.findall(r"^- ", m.group(1), re.M)) if m else 0


def tidy(apply=False):
    RARE.mkdir(parents=True, exist_ok=True)
    moved = kept = 0
    skipped = 0
    for p in NOTES.glob("*.md"):
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
        except (OSError, FileNotFoundError):
            skipped += 1
            continue
        n_src, n_lnk = sources_count(txt), links_count(txt)
        if "sources:" in txt:
            txt = re.sub(r"^sources: \d+$", f"sources: {n_src}", txt, count=1, flags=re.M)
        else:
            txt = txt.replace("tags: [graph]\n", f"tags: [graph]\nsources: {n_src}\n", 1)
        if apply:
            try:
                p.write_text(txt, encoding="utf-8")
            except OSError:
                skipped += 1
                continue
        if n_src <= 1:          # encja of jednej pracy, prawie bez powiazan
            moved += 1
            if apply:
                try:
                    shutil.move(str(p), str(RARE / p.name))
                except OSError:
                    skipped += 1
        else:
            kept += 1
    if skipped:
        print(f"Pominięto {skipped} nieczytelnych plików.")
    print(f"{'Przeniesiono' if apply else 'Do przeniesienia'}: {moved} encji jednorazowych;"
          f" zostaje w głównym grafie: {kept}")
    if not apply:
        print("Run with --apply to execute.")


if __name__ == "__main__":
    import sys
    tidy(apply="--apply" in sys.argv)
