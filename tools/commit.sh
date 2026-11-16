#!/usr/bin/env bash
# Zapis zmiany w historii - tylko gdy kontrola przechodzi (zepsuty kod nie trafia do historii)
cd ~/labai || exit 1
mkdir -p win && cp "${LABAI_WIN:-/mnt/c/Users/<użytkownik>/labai/labai_win.py}" win/ 2>/dev/null
if ! python3 tools/check.py > /tmp/labai-check.log 2>&1; then
    grep -E "BŁĄD|Wynik" /tmp/labai-check.log
    echo "NIE zapisano - najpierw napraw błędy (pełny wynik: /tmp/labai-check.log)"
    exit 1
fi
git add -A
if git diff --cached --quiet; then echo "brak zmian do zapisania"; exit 0; fi
git commit -qm "${1:-zmiana}" && echo "zapisano: $(git log -1 --format='%h %s')"
