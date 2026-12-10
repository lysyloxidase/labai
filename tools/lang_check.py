#!/usr/bin/env python3
"""Language rule: all code is in English - comments, docstrings, messages, prompts, identifiers.

Flags lines in tracked (or new, not ignored) .py/.sh files that contain Polish diacritics or common
Polish words. A line that must stay Polish carries the marker `pl-ok` with a reason, e.g.
    CUES = ("tej pracy", "the paper")  # pl-ok: matches what the user types
Allowed reasons: matching user input in Polish, names of existing files/folders on disk
(vault/graf, zrodla, rozmowy, ...), reading data written by older versions.

Usage:  python3 tools/lang_check.py          list offending lines, exit 1 if any
        python3 tools/lang_check.py FILE...  check only these files"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKER = "pl-ok"
DIACRITICS = re.compile(r"[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]")
WORDS = re.compile(r"(?<![\w-])(?:" + "|".join([
    r"nie", r"jest", r"sa", r"sie", r"oraz", r"zeby", r"gdy", r"gdzie", r"przez", r"tylko", r"albo",
    r"czy", r"jak", r"dla", r"bez", r"jako", r"wiec", r"juz", r"tez", r"lub", r"potem", r"najpierw",
    r"teraz", r"jesli", r"moze", r"trzeba", r"nalezy", r"uwaga", r"zwraca", r"kazd\w*", r"ktor\w+",
    r"wszystk\w*", r"zapis\w*", r"plik\w*", r"odpowiedz\w*", r"pytani\w*", r"wynik\w*", r"zadani\w*",
    r"brak\w*", r"uslug\w*", r"kolejk\w*", r"raport\w*", r"zrodl\w*", r"prac[aey]", r"zdani\w*",
    r"cytat\w*", r"werdykt\w*", r"notatk\w*", r"encj\w*", r"relacj\w*", r"scal\w*", r"temat\w*",
    r"ustalen\w*", r"pamiec\w*", r"sprawdz\w*", r"blad\w*", r"bledy", r"kopi[aie]", r"wczytan\w*",
    r"liczba", r"dopis\w*", r"usun\w*", r"poprzedn\w*", r"nowy", r"nowe", r"stary", r"stare",
    r"rozmow\w*", r"spor\w*", r"tryb\w*", r"przypad\w*", r"pomiar\w*", r"strażnik\w*", r"straznik\w*",
    r"odlozon\w*", r"uszkodzon\w*", r"potwierdz\w*", r"luk[ai]", r"wzgl\w*",
]) + r")(?![\w-])", re.I)


def files(argv):
    if argv:
        return [Path(a).resolve() for a in argv]
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
                         capture_output=True, text=True, check=True).stdout.split("\n")
    return [ROOT / f for f in out if f.endswith((".py", ".sh")) and not f.endswith("lang_check.py")]


def offending(path):
    bad = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if MARKER in line:
            continue
        if DIACRITICS.search(line) or WORDS.search(line):
            bad.append((n, line.strip()))
    return bad


def main(argv):
    total = 0
    for f in files(argv):
        if not f.exists():
            continue
        for n, line in offending(f):
            total += 1
            print(f"{f.relative_to(ROOT)}:{n}: {line[:140]}")
    print(f"\n{total} line(s) not in English" if total else "All code is in English.")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
