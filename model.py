#!/usr/bin/env python3
"""2車単ペアモデル: 市場オッズ＋特徴 → 的中確率。時系列で分割し、ホールドアウトで回収率を検証"""
import sys, pandas as pd, numpy as np, lightgbm as lgb
from sklearn.metrics import log_loss
sys.path.insert(0, "/home/claude/keirin-model")
from features import athlete_table, pair_table

df = pd.read_parquet("/home/claude/keirin-model/athletes_feat.parquet")
odf = pd.read_parquet("/home/claude/keirin-model/nirentan.parquet")
p = pair_table(df, odf)
p = p[(p.odds < 150) & p.odds.notna()].copy()
print("pairs:", len(p), "races:", p.groupby(["open_day", "vel", "race_num"]).ngroups, "days:", p.open_day.nunique())

num = ["a_point", "a_point_diff", "a_point_rank", "a_win_rate", "a_rentai", "a_nige", "a_makuri", "a_sashi", "a_mark", "a_S", "a_B",
       "a_c1", "a_c2", "a_c3", "a_cout", "a_age", "a_gear", "a_jiriki_share", "a_line_pos", "a_line_size", "a_single", "a_leader_point", "a_leader_B", "a_leader_is_top",
       "b_point", "b_point_diff", "b_point_rank", "b_win_rate", "b_rentai", "b_nige", "b_makuri", "b_sashi", "b_mark", "b_S", "b_B",
       "b_c1", "b_c2", "b_c3", "b_cout", "b_age", "b_gear", "b_jiriki_share", "b_line_pos", "b_line_size", "b_single", "b_leader_point", "b_leader_B", "b_leader_is_top",
       "a_n", "a_n_lines", "a_has_lines", "same_line", "b_behind_a", "a_behind_b", "odds", "imp_n", "a_win_imp", "b_win_imp"]
cat = ["a_leg", "b_leg", "a_cls_s", "b_cls_s", "a_pmark", "b_pmark", "a_event_type", "a_grade", "a_night", "a_girls"]
X = p[num].astype(float).copy()
for c in cat:
    X[c] = p[c].astype("category")
y = p.hit.values
days = sorted(p.open_day.unique())
cut = days[int(len(days) * 0.75)]
tr, te = (p.open_day < cut).values, (p.open_day >= cut).values
print("train days <", cut, " test days:", len([d for d in days if d >= cut]))

m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.02, num_leaves=31, min_child_samples=200, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.7, reg_lambda=5, verbose=-1)
m.fit(X[tr], y[tr], eval_set=[(X[te], y[te])], callbacks=[lgb.early_stopping(50, verbose=False)])
pr = m.predict_proba(X[te])[:, 1]
mk = p.imp_n.values[te] * 0.75  # 市場確率（控除込みの実効）
print("logloss model %.5f  market(imp_n) %.5f  market*0.75 %.5f" % (log_loss(y[te], pr), log_loss(y[te], p.imp_n.values[te]), log_loss(y[te], np.clip(mk, 1e-6, 1))))
# 回収率シミュレーション: EV = pr*odds
te_p = p[te].copy(); te_p["pr"] = pr; te_p["ev"] = te_p.pr * te_p.odds
for th in [1.0, 1.1, 1.2, 1.3, 1.5]:
    s = te_p[te_p.ev >= th]
    if len(s) == 0: continue
    ret = (s.hit * s.odds).sum() / len(s)
    print(f"EV>={th}: bets={len(s):6d} races={s.groupby(['open_day','vel','race_num']).ngroups:5d} hits={s.hit.sum():4d} 回収率={ret*100:.1f}%  avg_odds={s.odds.mean():.1f}")
# by odds bucket among EV>=1.1
s = te_p[te_p.ev >= 1.1]
if len(s):
    s["bk"] = pd.cut(s.odds, [0, 5, 10, 20, 40, 80, 10000])
    print(s.groupby("bk", observed=True).apply(lambda g: pd.Series(dict(n=len(g), hits=g.hit.sum(), ret=(g.hit * g.odds).sum() / len(g)))).round(3))
imp = pd.Series(m.feature_importances_, index=X.columns).sort_values(ascending=False)
print(imp.head(25))
