#!/usr/bin/env python3
"""Language rule: everything in the repository is in English - code, comments, docstrings, messages,
prompts, identifiers, docs, config comments and commit messages.

Flags lines in tracked (or new, not ignored) text files that contain Polish diacritics or common
Polish words. A line that must stay Polish carries the marker `pl-ok` with a reason, e.g.
    CUES = ("tej pracy", "the paper")  # pl-ok: matches what the user types
Allowed reasons: matching user input in Polish, names of existing files/folders on disk
(vault/graf, zrodla, rozmowy, ...), reading data written by older versions.

Usage:  python3 tools/lang_check.py            list offending lines, exit 1 if any
        python3 tools/lang_check.py FILE...    check only these files
        python3 tools/lang_check.py --message MSGFILE   check a commit message (git commit-msg hook:
                                               ln -s ../../tools/commit-msg .git/hooks/commit-msg)"""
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
    # typical commit-message vocabulary
    r"zmian\w*", r"dodaj\w*", r"dodan\w*", r"popraw\w*", r"wylacz\w*", r"wyłącz\w*", r"modu[lł](?:u|y|ow|ów)?",
    r"krok", r"stan", r"wyjsciow\w*", r"testow\w*", r"regu[lł][ayę]?", r"falszyw\w*", r"[lł]aczy", r"s[lł]ucha",
    r"sciezk\w*", r"uzytkownik\w*", r"przygotow\w*", r"ca[lł]y", r"angielsku", r"polsku", r"weryfikator\w*",
    r"dopisk\w*", r"czesc", r"takze", r"zdejmuje", r"warstw\w*", r"bibliotek\w*", r"lokalnie",
    r"licencj\w*", r"brakujac\w*", r"potok\w*", r"pulapk\w*", r"srodowisk\w*", r"propozycj\w*",
    r"przeglad\w*", r"nasyceni\w*", r"pomost\w*", r"jakosci", r"czasie", r"znane", r"zasady", r"opis(?:u|y|em)?",
    r"okno", r"przelacznik\w*", r"uruchom\w*", r"napraw\w*",
]) + r")(?![\w-])", re.I)


def files(argv):
    if argv:
        return [Path(a).resolve() for a in argv]
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
                         capture_output=True, text=True, check=True).stdout.split("\n")
    skip = ("lang_check.py", "LICENSE", "requirements.txt")      # detector word list; third-party text
    return [ROOT / f for f in out if f and not f.endswith(skip) and _is_text(ROOT / f)]


def _is_text(path):
    try:
        path.read_text(encoding="utf-8")
        return True
    except (UnicodeDecodeError, OSError):
        return False


def offending(path):
    bad = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if MARKER in line:
            continue
        if DIACRITICS.search(line) or WORDS.search(line):
            bad.append((n, line.strip()))
    return bad


def check_message(path):
    """Commit message: every non-comment line must be English (no pl-ok escape here)."""
    bad = [ln for ln in Path(path).read_text(encoding="utf-8").splitlines()
           if not ln.startswith("#") and (DIACRITICS.search(ln) or WORDS.search(ln))]
    for ln in bad:
        print(f"commit message not in English: {ln[:140]}")
    return 1 if bad else 0


def main(argv):
    if argv[:1] == ["--message"]:
        return check_message(argv[1])
    total = 0
    for f in files(argv):
        if not f.exists():
            continue
        for n, line in offending(f):
            total += 1
            print(f"{f.relative_to(ROOT)}:{n}: {line[:140]}")
    print(f"\n{total} line(s) not in English" if total else "Everything is in English.")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
