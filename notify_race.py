#!/usr/bin/env python3
"""締切直前の再計算: python3 notify_race.py YYYY-MM-DD VEL_CODE RACE_NUM
そのレースだけ最新オッズで計算し、候補があれば通知文を出す。無ければ NO_PICKS。"""
import sys, pickle, pandas as pd, numpy as np
sys.path.insert(0, "/home/claude/keirin-model")
import features as F
from predict import race_rows

day, vel, rn = sys.argv[1], sys.argv[2], int(sys.argv[3])
M = pickle.load(open("/home/claude/keirin-model/model.pkl", "rb")); F.CAT_LEVELS.update(M["cat_levels"])
df, odf = race_rows(day, vel, rn)
if df is None or odf is None or odf.empty:
    print("NO_PICKS (no odds)"); sys.exit()
df["event_type"] = df.event.map(F.event_type)
df["cls_s"] = df.cls.str.replace("Ｓ", "S").str.replace("Ａ", "A").str.replace("Ｌ", "L").str.replace("１", "1").str.replace("２", "2").str.replace("３", "3")
df["gear"] = pd.to_numeric(df.gear, errors="coerce")
tot = (df.nige + df.makuri + df.sashi + df.mark).replace(0, np.nan); df["jiriki_share"] = (df.nige + df.makuri) / tot
df = F.line_feats(df)
p = F.pair_table(df, odf); p = p[(p.odds < 150) & p.odds.notna()].copy()
if p.empty: print("NO_PICKS"); sys.exit()
p["pr"] = M["model"].predict_proba(F.design(p))[:, 1]
p["fair"] = 1 / p.pr; p["ev"] = p.pr * p.odds
sel = p[(p.ev >= 1.05) & (p.odds <= 12)].sort_values("ev", ascending=False)
if sel.empty: print("NO_PICKS"); sys.exit()
x0 = sel.iloc[0]
lines = [f"【締切直前 {x0.a_vel_name}{rn}R 締切{x0.a_sale_to}】各100円・2車単。今すぐ、画面オッズが下限以上かつ12倍以下なら買う"]
for _, x in sel.iterrows():
    lines.append(f"{x.deme}（{x.a_name}→{x.b_name}） 下限{round(x.fair*1.02,1)}倍（今{x.odds}）")
print("\n".join(lines))
