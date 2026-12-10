#!/usr/bin/env bash
# Restart the service only with code that passes the check
cd ~/labai || exit 1
if ! python3 tools/check.py > /tmp/labai-check.log 2>&1; then
    grep -E "FAIL|Result" /tmp/labai-check.log
    echo "NOT restarting - the check found failures (full output: /tmp/labai-check.log)"
    exit 1
fi
pkill -f labai_service.py; sleep 2
exec python app/labai_service.py
