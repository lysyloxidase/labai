"""Scalanie duplikatow w grafie wiedzy: normalizacja nazw + laczenie notatek."""
import json
import re
import shutil
import unicodedata
from collections import defaultdict
from pathlib import Path

VAULT = Path.home() / "labai" / "vault"
NOTES = VAULT / "graf"
SRC = VAULT / "zrodla"
BACKUP = VAULT / ".graf_kopia"
ALIASES = NOTES / ".synonimy.json"

STOP = {"ai", "cs", "cue", "bag", "cf", "ben", "bei", "abfe", "cmas", "cmcs", "cphdsd"}
NOISE = re.compile(r"^(the|a|an|w|we|na|do|z|ze)\s+", re.I)
# Tylko warianty zapisu tej samej nazwy. NIE obcinamy slow znaczacych
# (inhibitor, therapy, mutations), bo "PARP" i "PARP inhibitors" to rozne encje.
GREEK = set("αβγδεζηθικλμνξοπρστυφχψω")


def _distinguishing(a, b):
    """True, gdy nazwy roznia sie czyms znaczacym: litera grecka, +/-, cyfra izoformy."""
    ga, gb = {c for c in a.lower() if c in GREEK}, {c for c in b.lower() if c in GREEK}
    if ga != gb:
        return True
    sa = re.findall(r"[+-]", a)
    sb = re.findall(r"[+-]", b)
    if sa.count("+") != sb.count("+") or sa.count("-") != sb.count("-"):
        if "+" in sa + sb:          # p53+/- vs p53-/-
            return True
    return False


SUFFIX = re.compile(r"\s+(assays?)$", re.I)


def norm(name):
    """Klucz porownawczy: bez ogonkow, malymi literami, bez laczników i koncowek technicznych."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = NOISE.sub("", s)
    s = re.sub(r"[-_/]+", " ", s)
    s = re.sub(r"[^a-z0-9 ]", "", s)
    s = SUFFIX.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def pick_main(names):
    """Kanoniczna nazwa: preferuj polska (z ogonkami), potem dluzsza, potem alfabetycznie."""
    def key(n):
        polish = any(c in n for c in "ąćęłńóśźż")
        return (not polish, -len(n), n)
    return sorted(names, key=key)[0]


def backlinks(name, all_names):
    return [n for n in all_names if n != name]


def merge(dry_run=True, min_sources=1):
    NOTES.mkdir(parents=True, exist_ok=True)
    files = {p.stem: p for p in NOTES.glob("*.md")}
    groups = defaultdict(list)
    for stem in files:
        k = norm(stem)
        if not k or k in STOP or len(k) < 2:
            continue
        groups[k].append(stem)

    plan = {k: v for k, v in groups.items() if len(v) > 1}
    # nie scalaj nazw roznich sie litera grecka, +/- albo numerem izoformy
    _clean = {}
    for _k, _v in plan.items():
        _keep = [_v[0]]
        for _n in _v[1:]:
            if not any(_distinguishing(_n, _m) for _m in _keep):
                _keep.append(_n)
        if len(_keep) > 1:
            _clean[_k] = _keep
    _blocked = len(plan) - len(_clean)
    plan = _clean
    drop = [s for s in files if norm(s) in STOP or len(norm(s)) < 2]

    if dry_run:
        print(f"Encji: {len(files)}   grup do scalenia: {len(plan)} (zablokowano {_blocked})   do usunięcia (szum): {len(drop)}")
        print(f"Po scaleniu zostanie ok. {len(groups) - len(plan) + len(plan)} unikalnych\n")
        for k, v in sorted(plan.items(), key=lambda x: -len(x[1]))[:25]:
            print(f"  {pick_main(v)}  ←  {', '.join(n for n in v if n != pick_main(v))}")
        if drop:
            print("\nSzum do usunięcia:", ", ".join(drop[:20]))
        return {"groups": len(plan), "drop": len(drop)}

    if not BACKUP.exists():
        shutil.copytree(NOTES, BACKUP)
        print("Kopia zapasowa:", BACKUP)

    alias_map = {}
    for k, names in plan.items():
        main = pick_main(names)
        others = [n for n in names if n != main]
        main_path = files[main]
        txt = main_path.read_text(encoding="utf-8")
        for other in others:
            other_txt = files[other].read_text(encoding="utf-8")
            for section in ("## Links", "## Sources"):
                block = re.search(rf"{section}\n(.*?)(?=\n## |\Z)", other_txt, re.S)
                if not block:
                    continue
                for line in block.group(1).splitlines():
                    line = line.strip()
                    if line.startswith("- ") and line not in txt:
                        txt = txt.replace(f"{section}\n", f"{section}\n{line}\n", 1)
            files[other].unlink()
            alias_map[other] = main
        if others:
            alias_line = "aliasy: [" + ", ".join(f'"{o}"' for o in others) + "]"
            txt = re.sub(r"(^---\n)", rf"\1{alias_line}\n", txt, count=1)
        main_path.write_text(txt, encoding="utf-8")

    for s in drop:
        if files[s].exists():
            files[s].unlink()
            alias_map[s] = None

    # przekierowanie wikilinkow w notatkach encji i zrodel
    for p in list(NOTES.glob("*.md")) + list(SRC.glob("*.md")):
        t = p.read_text(encoding="utf-8")
        out = t
        for old, new in alias_map.items():
            if f"[[{old}" not in out:
                continue
            out = (re.sub(rf"\[\[{re.escape(old)}(\|[^\]]*)?\]\]", f"[[{new}]]", out) if new
                   else re.sub(rf"^.*\[\[{re.escape(old)}(\|[^\]]*)?\]\].*$\n?", "", out, flags=re.M))
        if out != t:
            p.write_text(out, encoding="utf-8")

    ALIASES.write_text(json.dumps(alias_map, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Scalono {len(plan)} grup, usunięto {len(drop)} szumowych. "
          f"Zostało {len(list(NOTES.glob('*.md')))} encji.")
    return {"merged": len(plan), "dropped": len(drop)}


if __name__ == "__main__":
    import sys
    merge(dry_run="--apply" not in sys.argv)