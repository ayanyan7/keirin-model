#!/usr/bin/env python3
"""スケジュール実行用: 今日の候補のうち、今から WINDOW 時間以内に締切のものだけを短い文で出す。
出力が空なら候補なし。"""
import sys, subprocess, datetime as dt, pandas as pd, io, os
WINDOW_H = float(sys.argv[1]) if len(sys.argv) > 1 else 3.5
JST = dt.timezone(dt.timedelta(hours=9))
now = dt.datetime.now(JST); day = now.strftime("%Y-%m-%d")
os.chdir("/home/claude/keirin-model")
r = subprocess.run(["python3", "predict.py", day], capture_output=True, text=True)
path = f"/home/claude/keirin-model/picks_{day}.csv"
if not os.path.exists(path):
    print("NO_PICKS (predict failed or no races)"); print(r.stderr[-500:]); sys.exit()
p = pd.read_csv(path, dtype=str)
if p.empty: print("NO_PICKS"); sys.exit()
def to_dt(s):
    try:
        h, m = map(int, s.split(":")); return now.replace(hour=h, minute=m, second=0, microsecond=0)
    except: return None
p["close"] = p.a_sale_to.map(to_dt)
p = p[p.close.notna()]
p = p[(p.close > now + dt.timedelta(minutes=5)) & (p.close <= now + dt.timedelta(hours=WINDOW_H))]
if p.empty: print("NO_PICKS"); sys.exit()
lines = [f"【競輪 候補 {now.strftime('%m/%d %H:%M')}時点】各100円・2車単。画面オッズが「下限以上 かつ 12倍以下」のときだけ買う"]
for _, x in p.iterrows():
    lines.append(f"{x.a_vel_name}{x.race_num}R 締切{x.a_sale_to} {x.deme}（{x.a_name}→{x.b_name}） 下限{x.buy_if_odds_ge}倍（今{x.odds}）")
print("\n".join(lines))
# 予約用（機械可読）: SCHEDULE 場コード レース番号 締切HH:MM
seen=set()
for _, x in p.iterrows():
    key=(x.vel, x.race_num)
    if key in seen: continue
    seen.add(key)
    print(f"SCHEDULE {x.vel} {x.race_num} {x.a_sale_to}")
# 待機指示: 一番近い締切のレース（締切8分前の時刻）
first = p.sort_values("close").iloc[0]
t = (first.close - dt.timedelta(minutes=8)).strftime("%H:%M")
print(f"WAIT_UNTIL {t} {first.vel} {first.race_num} {day}")
