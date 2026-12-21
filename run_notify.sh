#!/bin/bash
# スケジュール実行用: 依存を入れて候補を出す（出力は隠さない）
set -e
cd /home/claude/keirin-model
echo "[1/2] pip install"
pip install -r requirements.txt --break-system-packages
echo "[2/2] notify_picks ${1:-1.0}h"
python3 notify_picks.py "${1:-1.0}"
