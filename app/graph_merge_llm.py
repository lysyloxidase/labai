"""Scalanie duplikatow - etap 2: kandydaci po podobienstwie nazw + decyzja modelu."""
import json
import re
import shutil
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import ollama

from graph_merge import ALIASES, NOTES, SRC, VAULT, norm, pick_main

OLLAMA = "http://localhost:11434"
MODEL = "qwen35-rag"
BACKUP2 = VAULT / ".graf_kopia2"
MAX_CLUSTER = 8
BATCH = 8


class UF:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def contained(a, b):
    return re.search(rf"\b{re.escape(a)}\b", b) or re.search(rf"\b{re.escape(b)}\b", a)


def clusters(names):
    """Grupy kandydatow: wspolny rzadki token, zawieranie sie nazw albo wysokie podobienstwo."""
    keys = {n: norm(n) for n in names}
    buckets = defaultdict(list)
    for n, k in keys.items():
        for t in set(k.split()):
            if len(t) >= 3:
                buckets[t].append(n)
    uf = UF(names)
    for t, group in buckets.items():
        if len(group) > 20:
            continue
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                ka, kb = keys[a], keys[b]
                if contained(ka, kb) or SequenceMatcher(None, ka, kb).ratio() >= 0.62:
                    uf.union(a, b)
    by_letter = defaultdict(list)
    for n, k in keys.items():
        if k:
            by_letter[k[0]].append(n)
    for group in by_letter.values():
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                if SequenceMatcher(None, keys[a], keys[b]).ratio() >= 0.80:
                    uf.union(a, b)
    out = defaultdict(list)
    for n in names:
        out[uf.find(n)].append(n)
    return [sorted(v) for v in out.values() if 1 < len(v) <= MAX_CLUSTER]


def ask_model(batch):
    listing = "\n".join(f"Grupa {i}: " + " | ".join(c) for i, c in enumerate(batch, 1))
    prompt = (
        "Below are groups of scientific concept names. In each group, say which names mean EXACTLY the same "
        "concept (synonyms, spelling variants, abbreviation and full form). Names for related but "
        "different concepts (a protein and its inhibitor, a process and its measure) are NOT the same.\n"
        "Use only names from the list, do not change their spelling. Skip groups with no synonyms.\n"
        'Reply with JSON only: {"grupy": [["name", "name"], ["name", "name", "name"]]}\n\n'
        + listing)
    r = ollama.Client(host=OLLAMA).chat(
        model=MODEL, messages=[{"role": "user", "content": prompt}], think=False,
        format="json", options={"temperature": 0.0, "num_predict": 900})
    allowed = {n for c in batch for n in c}
    out = []
    for g in (json.loads(r.message.content).get("grupy") or []):
        g = [x for x in g if isinstance(x, str) and x in allowed]
        if len(set(g)) > 1:
            out.append(sorted(set(g)))
    return out


def merge_groups(groups):
    if not BACKUP2.exists():
        shutil.copytree(NOTES, BACKUP2)
        print("Kopia zapasowa:", BACKUP2)
    alias_map = {}
    for names in groups:
        paths = {n: NOTES / f"{n}.md" for n in names if (NOTES / f"{n}.md").exists()}
        if len(paths) < 2:
            continue
        main = pick_main(list(paths))
        txt = paths[main].read_text(encoding="utf-8")
        for other, p in paths.items():
            if other == main:
                continue
            other_txt = p.read_text(encoding="utf-8")
            for section in ("## Links", "## Sources"):
                block = re.search(rf"{section}\n(.*?)(?=\n## |\Z)", other_txt, re.S)
                if not block:
                    continue
                for line in block.group(1).splitlines():
                    line = line.strip()
                    if line.startswith("- ") and line not in txt:
                        txt = txt.replace(f"{section}\n", f"{section}\n{line}\n", 1)
            p.unlink()
            alias_map[other] = main
        others = [n for n in paths if n != main]
        if others:
            alias_line = "aliasy: [" + ", ".join(f'"{o}"' for o in others) + "]"
            txt = re.sub(r"(^---\n)", rf"\1{alias_line}\n", txt, count=1)
        paths[main].write_text(txt, encoding="utf-8")
    for p in list(NOTES.glob("*.md")) + list(SRC.glob("*.md")):
        t = p.read_text(encoding="utf-8")
        out = t
        for old, new in alias_map.items():
            if f"[[{old}" in out:
                out = re.sub(rf"\[\[{re.escape(old)}(\|[^\]]*)?\]\]", f"[[{new}]]", out)
        if out != t:
            p.write_text(out, encoding="utf-8")
    try:
        old_map = json.loads(ALIASES.read_text(encoding="utf-8"))
    except Exception:
        old_map = {}
    old_map.update(alias_map)
    ALIASES.write_text(json.dumps(old_map, ensure_ascii=False, indent=1), encoding="utf-8")
    return alias_map


def run(dry_run=True):
    names = sorted(p.stem for p in NOTES.glob("*.md"))
    cl = clusters(names)
    print(f"Entities: {len(names)}   candidate groups: {len(cl)}   model calls: {len(cl) // BATCH + 1}")
    confirmed = []
    for i in range(0, len(cl), BATCH):
        batch = cl[i:i + BATCH]
        try:
            confirmed += ask_model(batch)
        except Exception as e:
            print("  (batch skipped:", e, ")")
        print(f"  {min(i + BATCH, len(cl))}/{len(cl)}  potwierdzonych grup: {len(confirmed)}")
    if dry_run:
        print(f"\nDo scalenia: {len(confirmed)} grup\n")
        for g in confirmed[:40]:
            main = pick_main(g)
            print(f"  {main}  ←  {', '.join(n for n in g if n != main)}")
        print("\nRun with --apply to merge.")
        return
    alias_map = merge_groups(confirmed)
    print(f"Merged {len(confirmed)} groups, removed {len(alias_map)} notes. "
          f"{len(list(NOTES.glob('*.md')))} entities left.")


if __name__ == "__main__":
    import sys
    run(dry_run="--apply" not in sys.argv)