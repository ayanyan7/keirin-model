#!/usr/bin/env python3
"""選手行テーブルにライン特徴を付け、2車単ペア行テーブルを作る"""
import pandas as pd, numpy as np, re

def line_feats(df):
    out = []
    for key, g in df.groupby(["open_day", "vel", "race_num"], sort=False):
        nar = g.narabi.iloc[0] or ""
        lines = [l.split("-") for l in nar.split("|") if l] if ("|" in nar or "-" in nar) else []
        pos, lid, lsize, leader = {}, {}, {}, {}
        for i, l in enumerate(lines):
            for j, c in enumerate(l):
                try: c = int(c)
                except: continue
                pos[c] = j + 1; lid[c] = i; lsize[c] = len(l); leader[c] = int(l[0])
        pts = dict(zip(g.car, g.point)); Bs = dict(zip(g.car, g.B))
        maxpt = g.point.max()
        for _, r in g.iterrows():
            c = r.car; ld = leader.get(c)
            out.append(dict(
                has_lines=int(bool(lines)), n_lines=len(lines), line_pos=pos.get(c, 0), line_size=lsize.get(c, 0),
                single=int(lsize.get(c, 0) == 1), line_id=lid.get(c, -1),
                leader_point=pts.get(ld, np.nan), leader_B=Bs.get(ld, np.nan),
                leader_is_top=int(ld is not None and pts.get(ld, -1) == maxpt),
                point_diff=r.point - maxpt,
                n_jiriki=int(sum(1 for l in lines if l)),  # = n_lines, 自力の数の近似
            ))
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(out)], axis=1)

EVENT_MAP = {"予選": "yosen", "準決": "jun", "決勝": "final", "特選": "tokusen", "一般": "ippan", "選抜": "senbatsu", "優秀": "yushu", "特秀": "yushu"}
def event_type(s):
    s = s or ""
    for k, v in EVENT_MAP.items():
        if k in s: return v
    return "other"

def athlete_table(path="/home/claude/keirin-model/athletes.parquet"):
    df = pd.read_parquet(path)
    df["event_type"] = df.event.map(event_type)
    df["cls_s"] = df.cls.str.replace("Ｓ", "S").str.replace("Ａ", "A").str.replace("Ｌ", "L").str.replace("１", "1").str.replace("２", "2").str.replace("３", "3")
    df["gear"] = pd.to_numeric(df.gear, errors="coerce")
    tot = (df.nige + df.makuri + df.sashi + df.mark).replace(0, np.nan)
    df["jiriki_share"] = (df.nige + df.makuri) / tot
    df = line_feats(df)
    return df

def pair_table(df, odf):
    """2車単の全組み合わせ行: a(1着候補), b(2着候補) の特徴 + 同ライン関係 + 市場オッズ"""
    a = df.add_prefix("a_"); b = df.add_prefix("b_")
    key = ["open_day", "vel", "race_num"]
    a = a.rename(columns={f"a_{k}": k for k in key}); b = b.rename(columns={f"b_{k}": k for k in key})
    p = a.merge(b, on=key)
    p = p[p.a_car != p.b_car]
    p["deme"] = p.a_car.astype(str) + "-" + p.b_car.astype(str)
    p = p.merge(odf[key + ["deme", "odds", "hit"]], on=key + ["deme"], how="inner")
    p["same_line"] = (p.a_line_id == p.b_line_id) & (p.a_line_id >= 0)
    p["b_behind_a"] = p.same_line & (p.b_line_pos == p.a_line_pos + 1)
    p["a_behind_b"] = p.same_line & (p.a_line_pos == p.b_line_pos + 1)
    p["imp"] = 1 / p.odds
    tot = p.groupby(key).imp.transform("sum")
    p["imp_n"] = p.imp / tot
    return p

NUM = ["a_point", "a_point_diff", "a_point_rank", "a_win_rate", "a_rentai", "a_nige", "a_makuri", "a_sashi", "a_mark", "a_S", "a_B",
       "a_c1", "a_c2", "a_c3", "a_cout", "a_age", "a_gear", "a_jiriki_share", "a_line_pos", "a_line_size", "a_single", "a_leader_point", "a_leader_B", "a_leader_is_top",
       "b_point", "b_point_diff", "b_point_rank", "b_win_rate", "b_rentai", "b_nige", "b_makuri", "b_sashi", "b_mark", "b_S", "b_B",
       "b_c1", "b_c2", "b_c3", "b_cout", "b_age", "b_gear", "b_jiriki_share", "b_line_pos", "b_line_size", "b_single", "b_leader_point", "b_leader_B", "b_leader_is_top",
       "a_n", "a_n_lines", "same_line", "b_behind_a", "a_behind_b", "odds", "imp_n", "a_win_imp", "b_win_imp"]
CAT = ["a_leg", "b_leg", "a_cls_s", "b_cls_s", "a_pmark", "b_pmark", "a_event_type", "a_grade", "a_night", "a_girls"]
CAT_LEVELS = {}

def design(p, fit=False):
    X = p[NUM].astype(float).copy()
    for c in CAT:
        if fit: CAT_LEVELS[c] = sorted(p[c].dropna().astype(str).unique())
        X[c] = pd.Categorical(p[c].astype(str).where(p[c].notna(), None), categories=CAT_LEVELS.get(c))
    return X
