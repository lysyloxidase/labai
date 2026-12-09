#!/usr/bin/env bash
# Uruchomienie LabAI od zera: sprawdza i podnosi Ollame, Qdrant i usluge.
cd ~/labai || exit 1
ok(){ printf '  OK   %s\n' "$1"; }
bad(){ printf '  BRAK %s\n' "$1"; }

echo "== 1. Ollama (Windows) =="
if curl -s -m 5 http://localhost:11434/api/tags >/dev/null 2>&1; then
    ok "odpowiada"
    powershell.exe -NoProfile -Command "ollama ps" 2>/dev/null | tail -n +2 | grep -q . \
        && ok "model zaladowany" || echo "       (model wejdzie przy pierwszym pytaniu)"
else
    bad "nie odpowiada - uruchamiam zadanie"
    powershell.exe -NoProfile -Command "Start-ScheduledTask -TaskName 'Ollama LabAI'" 2>/dev/null
    sleep 10
    curl -s -m 5 http://localhost:11434/api/tags >/dev/null 2>&1 && ok "wstala" || bad "nadal nie odpowiada"
fi

echo "== 2. Qdrant =="
if curl -s -m 5 http://localhost:6333/healthz >/dev/null 2>&1; then
    ok "dziala"
elif docker ps >/dev/null 2>&1; then
    (cd docker && docker compose up -d qdrant >/dev/null 2>&1)
    sleep 6
    curl -s -m 5 http://localhost:6333/healthz >/dev/null 2>&1 && ok "podniesiony" || bad "kontener nie wstal"
else
    bad "Docker Desktop nie dziala - uruchom go z menu Start i powtorz"
fi

echo "== 3. Usluga LabAI (:9000) =="
if pgrep -f labai_service.py >/dev/null; then
    ok "juz dziala"
else
    bad "nie dziala - w osobnej karcie terminala uruchom:  labai-restart"
fi
