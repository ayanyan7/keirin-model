# keirin-model
競輪2車単モデル（LightGBM）。chariloto.com のAPIから出走表・最終オッズ・結果を収集し、市場オッズ＋ライン特徴で的中確率を推定。
- collect.py: 収集 → keirin.db
- build.py / features.py: 分析テーブル
- eval.py: ローリング検証（2026-06〜12: EV>=1.05 & odds<=12 で回収率112%）
- train_final.py → model.pkl
- predict.py YYYY-MM-DD: 当日候補
- notify_picks.py H: H時間以内に締切の候補のみ
- run_notify.sh: 依存インストール＋notify（スケジュール実行用）
ルール: 1点100円、画面オッズが下限以上かつ12倍以下のときだけ買う。300点で判定。
