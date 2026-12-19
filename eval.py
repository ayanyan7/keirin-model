#!/usr/bin/env python3
"""時系列ローリング検証: 複数の分割で「EV>=th & odds<=cap」の回収率を見る"""
import sys, pandas as pd, numpy as np, lightgbm as lgb
from sklearn.metrics import log_loss
sys.path.insert(0, "/home/claude/keirin-model")
from features import pair_table

df = pd.read_parquet("/home/claude/keirin-model/athletes_feat.parquet")
odf = pd.read_parquet("/home/claude/keirin-model/nirentan.parquet")
p = pair_table(df, odf)
p = p[(p.odds < 150) & p.odds.notna()].copy()
num = ["a_point", "a_point_diff", "a_point_rank", "a_win_rate", "a_rentai", "a_nige", "a_makuri", "a_sashi", "a_mark", "a_S", "a_B",
       "a_c1", "a_c2", "a_c3", "a_cout", "a_age", "a_gear", "a_jiriki_share", "a_line_pos", "a_line_size", "a_single", "a_leader_point", "a_leader_B", "a_leader_is_top",
       "b_point", "b_point_diff", "b_point_rank", "b_win_rate", "b_rentai", "b_nige", "b_makuri", "b_sashi", "b_mark", "b_S", "b_B",
       "b_c1", "b_c2", "b_c3", "b_cout", "b_age", "b_gear", "b_jiriki_share", "b_line_pos", "b_line_size", "b_single", "b_leader_point", "b_leader_B", "b_leader_is_top",
       "a_n", "a_n_lines", "same_line", "b_behind_a", "a_behind_b", "odds", "imp_n", "a_win_imp", "b_win_imp"]
cat = ["a_leg", "b_leg", "a_cls_s", "b_cls_s", "a_pmark", "b_pmark", "a_event_type", "a_grade", "a_night", "a_girls"]
X = p[num].astype(float).copy()
for c in cat: X[c] = p[c].astype("category")
y = p.hit.values
p["month"] = p.open_day.str[:7]
months = sorted(p.month.unique())
print("months:", months)
rows = []
allp = pd.Series(np.nan, index=p.index)
for i in range(3, len(months)):
    tr = p.month.isin(months[:i]).values; te = (p.month == months[i]).values
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.02, num_leaves=31, min_child_samples=300, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.7, reg_lambda=10, verbose=-1)
    m.fit(X[tr], y[tr])
    pr = m.predict_proba(X[te])[:, 1]
    allp[te] = pr
    ll_m, ll_k = log_loss(y[te], pr), log_loss(y[te], p.imp_n.values[te])
    t = p[te].copy(); t["pr"] = pr; t["ev"] = t.pr * t.odds
    for cap in [20, 40, 150]:
        for th in [1.05, 1.1, 1.2]:
            s = t[(t.ev >= th) & (t.odds <= cap)]
            rows.append(dict(test=months[i], cap=cap, th=th, bets=len(s), hits=int(s.hit.sum()),
                             ret=round(((s.hit * s.odds).sum() / len(s)) if len(s) else np.nan, 3), ll_model=round(ll_m, 5), ll_market=round(ll_k, 5)))
r = pd.DataFrame(rows)
print(r[(r.cap == 40) & (r.th == 1.1)].to_string(index=False))
print("\n== 集計（全テスト月合算）")
g = r.groupby(["cap", "th"]).apply(lambda d: pd.Series(dict(bets=d.bets.sum(), hits=d.hits.sum(), ret=round((d.ret * d.bets).sum() / d.bets.sum(), 3)))).reset_index()
print(g.to_string(index=False))
p["pr"] = allp
p.to_parquet("/home/claude/keirin-model/pairs_scored.parquet")
