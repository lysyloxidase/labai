#!/usr/bin/env bash
# Restart uslugi tylko z kodem, ktory przechodzi kontrole
cd ~/labai || exit 1
if ! python3 tools/check.py > /tmp/labai-check.log 2>&1; then
    grep -E "BŁĄD|Wynik" /tmp/labai-check.log
    echo "NIE restartuję - kontrola wykryła błędy (pełny wynik: /tmp/labai-check.log)"
    exit 1
fi
pkill -f labai_service.py; sleep 2
exec python app/labai_service.py
