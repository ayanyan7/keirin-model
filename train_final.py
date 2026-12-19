#!/usr/bin/env python3
import sys, pandas as pd, numpy as np, lightgbm as lgb, json, pickle
sys.path.insert(0, "/home/claude/keirin-model")
import features as F
df = pd.read_parquet("/home/claude/keirin-model/athletes_feat.parquet")
odf = pd.read_parquet("/home/claude/keirin-model/nirentan.parquet")
p = F.pair_table(df, odf); p = p[(p.odds < 150) & p.odds.notna()].copy()
X = F.design(p, fit=True); y = p.hit.values
m = lgb.LGBMClassifier(n_estimators=450, learning_rate=0.02, num_leaves=31, min_child_samples=300, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.7, reg_lambda=10, verbose=-1)
m.fit(X, y)
pickle.dump(dict(model=m, cat_levels=F.CAT_LEVELS, trained_on=dict(races=int(p.groupby(['open_day','vel','race_num']).ngroups), days=[p.open_day.min(), p.open_day.max()])), open("/home/claude/keirin-model/model.pkl", "wb"))
print("saved; races:", p.groupby(['open_day','vel','race_num']).ngroups, p.open_day.min(), "-", p.open_day.max())
