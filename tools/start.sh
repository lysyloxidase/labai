#!/usr/bin/env bash
# Start LabAI from scratch: checks and brings up Ollama, Qdrant and the service.
cd ~/labai || exit 1
ok(){ printf '  OK   %s\n' "$1"; }
bad(){ printf '  DOWN %s\n' "$1"; }

echo "== 1. Ollama (Windows) =="
if curl -s -m 5 http://localhost:11434/api/tags >/dev/null 2>&1; then
    ok "responding"
    powershell.exe -NoProfile -Command "ollama ps" 2>/dev/null | tail -n +2 | grep -q . \
        && ok "model loaded" || echo "       (model will load on the first question)"
else
    bad "not responding - starting the scheduled task"
    powershell.exe -NoProfile -Command "Start-ScheduledTask -TaskName 'Ollama LabAI'" 2>/dev/null
    sleep 10
    curl -s -m 5 http://localhost:11434/api/tags >/dev/null 2>&1 && ok "started" || bad "still not responding"
fi

echo "== 2. Qdrant =="
if curl -s -m 5 http://localhost:6333/healthz >/dev/null 2>&1; then
    ok "running"
elif docker ps >/dev/null 2>&1; then
    (cd docker && docker compose up -d qdrant >/dev/null 2>&1)
    sleep 6
    curl -s -m 5 http://localhost:6333/healthz >/dev/null 2>&1 && ok "started" || bad "container did not start"
else
    bad "Docker Desktop is not running - start it from the Start menu and retry"
fi

echo "== 3. LabAI service (:9000) =="
if pgrep -f labai_service.py >/dev/null; then
    ok "already running"
else
    bad "not running - in a separate terminal tab run:  labai-restart"
fi
