#!/bin/bash
# スケジュール実行用: 依存を入れて候補を出す
cd /home/claude/keirin-model || exit 1
pip install -q -r requirements.txt --break-system-packages >/dev/null 2>&1
python3 notify_picks.py "${1:-1.5}" 2>/dev/null | grep -v -i warning
