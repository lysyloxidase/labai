#!/usr/bin/env bash
# Commit a change - only when the check passes (broken code never enters the history)
cd ~/labai || exit 1
# Windows copy of the client: LABAI_WIN, else the first C:\Users\<user>\labai\labai_win.py found
WIN="${LABAI_WIN:-$(ls /mnt/c/Users/*/labai/labai_win.py 2>/dev/null | head -1)}"
mkdir -p win && [ -n "$WIN" ] && cp "$WIN" win/ 2>/dev/null
if ! python3 tools/check.py > /tmp/labai-check.log 2>&1; then
    grep -E "FAIL|Result" /tmp/labai-check.log
    echo "NOT committed - fix the failures first (full output: /tmp/labai-check.log)"
    exit 1
fi
git add -A
if git diff --cached --quiet; then echo "no changes to commit"; exit 0; fi
git commit -qm "${1:-change}" && echo "committed: $(git log -1 --format='%h %s')"
