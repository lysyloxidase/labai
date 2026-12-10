"""Merging duplicates in the knowledge graph: name normalisation + combining notes."""
import json
import re
import shutil
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path

VAULT = Path.home() / "labai" / "vault"
NOTES = VAULT / "graf"  # pl-ok: existing vault folder name
SRC = VAULT / "zrodla"  # pl-ok: existing vault folder name
ALIASES = NOTES / ".synonimy.json"  # pl-ok: existing alias-map file name

STOP = {"ai", "cs", "cue", "bag", "cf", "ben", "bei", "abfe", "cmas", "cmcs", "cphdsd"}
# only "the"/"an": stripping "na", "a", "z" ate Na (sodium), A beta (amyloid), Z score
NOISE = re.compile(r"^(the|an)\s+", re.I)
# Only spelling variants of the same name. Meaningful words are NOT stripped
# (inhibitor, therapy, mutations), because "PARP" and "PARP inhibitors" are different entities.
# Greek letters enter the comparison key as words: otherwise encode("ascii", "ignore") deleted them
# (Δψm -> "m", IL-1α and IL-1β -> "il 1"), and names shorter than 2 characters were dropped as noise
GREEK_NAMES = dict(zip("αβγδεζηθικλμνξοπρσςτυφχψω",
                       ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota",
                        "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "sigma",
                        "tau", "upsilon", "phi", "chi", "psi", "omega"]))


def _greek(name):
    """Greek letters in a name, written as a symbol or a word: TNF-α and TNF-alpha -> {'alpha'}."""
    low = unicodedata.normalize("NFKC", name).lower()
    found = {GREEK_NAMES[c] for c in low if c in GREEK_NAMES}
    return found | {g for g in set(GREEK_NAMES.values()) if re.search(rf"(?<![a-z]){g}(?![a-z])", low)}


def _distinguishing(a, b):
    """True when the names differ in something meaningful: a Greek letter, +/-, an isoform digit."""
    if _greek(a) != _greek(b):
        return True
    signs_a = re.findall(r"[+-]", a)
    signs_b = re.findall(r"[+-]", b)
    if signs_a.count("+") != signs_b.count("+") or signs_a.count("-") != signs_b.count("-"):
        if "+" in signs_a + signs_b:          # p53+/- vs p53-/-
            return True
    return False


SUFFIX = re.compile(r"\s+(assays?)$", re.I)


def norm(name):
    """Comparison key: no diacritics, lower case, no hyphens or technical suffixes."""
    s = unicodedata.normalize("NFKC", name).lower()           # NFKC: micro sign µ -> μ
    s = "".join(GREEK_NAMES.get(c, c) for c in s)
    s = s.replace("+", " plus ")                               # K+, H+, Ca2+ are not noise
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = NOISE.sub("", s)
    s = re.sub(r"[-_/]+", " ", s)
    s = re.sub(r"[^a-z0-9 ]", "", s)
    s = SUFFIX.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def pick_main(names):
    """Canonical name: prefer names without Polish diacritics, then the longer one, then alphabetical.

    Graph entity names are English (the extraction prompt asks for English names), so a variant with
    Polish diacritics is treated as the less canonical spelling."""
    def key(n):
        has_polish = any(c in n.lower() for c in "ąćęłńóśźż")  # pl-ok: Polish diacritics to detect
        return (has_polish, -len(n), n)
    return sorted(names, key=key)[0]


def backup():
    """Backup of entity and source notes BEFORE every --apply (separate folder with date and time)."""
    dest = VAULT / f".graf_kopia-{datetime.now():%Y%m%d-%H%M%S}"  # pl-ok: existing backup folder naming
    shutil.copytree(NOTES, dest / "graf")  # pl-ok: mirrors the vault folder name
    if SRC.exists():
        shutil.copytree(SRC, dest / "zrodla")  # pl-ok: mirrors the vault folder name
    print("Backup:", dest)
    return dest


def save_aliases(alias_map):
    """Adds to the alias map (earlier merges are kept)."""
    try:
        old = json.loads(ALIASES.read_text(encoding="utf-8"))
    except FileNotFoundError:
        old = {}
    old.update(alias_map)
    ALIASES.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")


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
    # do not merge names that differ by a Greek letter, +/- or an isoform number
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
        print(f"Entities: {len(files)}   groups to merge: {len(plan)} ({_blocked} blocked)   to remove (noise): {len(drop)}")
        print(f"About {len(groups) - len(plan) + len(plan)} unique entities will remain after merging\n")
        for k, v in sorted(plan.items(), key=lambda x: -len(x[1]))[:25]:
            print(f"  {pick_main(v)}  ←  {', '.join(n for n in v if n != pick_main(v))}")
        if drop:
            print("\nNoise to remove:", ", ".join(drop[:20]))
        return {"groups": len(plan), "drop": len(drop)}

    backup()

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
        if others:
            alias_line = "aliases: [" + ", ".join(f'"{o}"' for o in others) + "]"  # Obsidian frontmatter key
            txt = re.sub(r"(^---\n)", rf"\1{alias_line}\n", txt, count=1)
        # write the merged note first, only then delete the duplicates (an interruption loses nothing)
        main_path.write_text(txt, encoding="utf-8")
        for other in others:
            files[other].unlink()
            alias_map[other] = main

    for s in drop:
        if files[s].exists():
            files[s].unlink()
            alias_map[s] = None

    # redirect wikilinks in entity and source notes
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

    save_aliases(alias_map)
    print(f"Merged {len(plan)} groups, removed {len(drop)} noise notes. "
          f"{len(list(NOTES.glob('*.md')))} entities left.")
    return {"merged": len(plan), "dropped": len(drop)}


if __name__ == "__main__":
    import sys
    merge(dry_run="--apply" not in sys.argv)