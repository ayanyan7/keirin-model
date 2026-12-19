#!/usr/bin/env python3
"""DBから分析用テーブルを作る: races_flat (1行=1選手), odds_flat (1行=1買い目)"""
import sqlite3, json, re, pandas as pd, numpy as np

import os
DB = os.environ.get("KDB", "/home/claude/keirin-model/keirin.db")

def norm_name(s):  # 全角スペース除去
    return re.sub(r"[\s\u3000]+", "", s or "")

def load():
    con = sqlite3.connect(DB)
    races = con.execute("SELECT open_day, vel_code, race_num, race_info, odds FROM races WHERE race_info IS NOT NULL AND odds IS NOT NULL").fetchall()
    res = {(d, v, r): (json.loads(f), json.loads(p), n) for d, v, r, f, p, n in
           con.execute("SELECT open_day, vel_code, race_num, finish, payouts, narabi FROM results")}
    rows, orows = [], []
    for d, v, r, ri, od in races:
        ri = json.loads(ri); od = json.loads(od)
        box = ri.get("box") or {}
        if not box: continue
        ath = ri.get("race_athletes") or {}
        pred = ri.get("prediction") or {}
        prog = ri.get("race_program") or {}
        if (d, v, r) not in res: continue
        finish, pay, narabi = res[(d, v, r)]
        # finish rows: [着, 車番, 名前, 年齢, 府県, 期別, 級班, 着差, 上り, 決まり手, S/B, 個人状況]
        place = {}
        for f in finish:
            try:
                p = int(re.sub(r"\D", "", f[0]) or 0); car = int(f[1])
            except: continue
            place[car] = dict(place=p if p else None, kimarite=f[9] if len(f) > 9 else "", agari=f[8] if len(f) > 8 else "",
                              sb=f[10] if len(f) > 10 else "", status=f[0])
        # narabi -> line groups. chariloto narabi string like "1 6 4 2 3 7 5" has no separators,
        # so use prediction/periodic info from race_info if available; fallback: none
        n_entries = len(ath)
        # market: 2車単 odds -> implied win prob per car
        tan = {x["deme"]: float(x["normalize_rate"]) for x in od.get("odds", []) if x["bet_type"] == "nirentan" and x["is_valid"] and x.get("normalize_rate") not in (None, "")}
        inv = {k: 1.0 / v for k, v in tan.items() if v > 0 and v < 9999}
        tot = sum(inv.values()) or 1
        imp = {k: v / tot for k, v in inv.items()}  # normalized implied prob of exact 1-2
        win_imp = {}
        for k, p in imp.items():
            a = int(k.split("-")[0]); win_imp[a] = win_imp.get(a, 0) + p
        # result 1-2
        order = sorted([(x["place"], c) for c, x in place.items() if x["place"]])
        first = order[0][1] if order else None
        second = order[1][1] if len(order) > 1 else None
        marks = pred.get("marks") or []
        pts = sorted([a["average_point"] for a in ath.values()], reverse=True)
        for key, a in ath.items():
            car = a["entry_num"]
            rows.append(dict(
                open_day=d, vel=v, vel_name=box["vel_name"], race_num=r, grade=box["open_grade_code"],
                day_str=box["spent_days_string"], night=box.get("night_race_type"), girls=box.get("is_girls"),
                event=prog.get("event_name"), leading_class=prog.get("leading_class_name"), distance=prog.get("distance"),
                n=n_entries, car=car, waku=a["waku_num"], name=norm_name(a["name"]), age=a["age"],
                cls=a["class_name"] + a["group_name"], pref=a["pref_name"], period=a["graduate_period"],
                gear=a["gear_ratio"], point=a["average_point"] / 1000, point_rank=pts.index(a["average_point"]) + 1,
                win_rate=a["average_win"] / 10, rentai=a["average_rentai"] / 10,
                nige=a["nige_count"], sashi=a["sashi_count"], makuri=a["makuri_count"], mark=a["mark_count"],
                S=a["standing_count"], B=a["back_count"], leg=a["leg_quality"],
                c1=a["first_count"], c2=a["second_count"], c3=a["third_count"], cout=a["out_rank_count"],
                comment=a.get("comment"), pmark=marks[car - 1] if car - 1 < len(marks) else None,
                win_imp=win_imp.get(car), place=place.get(car, {}).get("place"), kimarite=place.get(car, {}).get("kimarite"),
                agari=place.get(car, {}).get("agari"), sb=place.get(car, {}).get("sb"), status=place.get(car, {}).get("status"),
                won=1 if first == car else 0, top2=1 if car in (first, second) else 0, narabi=narabi,
                pred_seq=";".join(pred.get("sequences") or []),
            ))
        for k, o in tan.items():
            a, b = k.split("-")
            orows.append(dict(open_day=d, vel=v, race_num=r, deme=k, odds=o, hit=1 if (first, second) == (int(a), int(b)) else 0,
                              grade=box["open_grade_code"], n=n_entries))
    return pd.DataFrame(rows), pd.DataFrame(orows)

if __name__ == "__main__":
    df, odf = load()
    df.to_parquet("/home/claude/keirin-model/athletes.parquet"); odf.to_parquet("/home/claude/keirin-model/nirentan.parquet")
    print(len(df), "athlete rows;", df.groupby(["open_day", "vel", "race_num"]).ngroups, "races;", len(odf), "odds rows")
