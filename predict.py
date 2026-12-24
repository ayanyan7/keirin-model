#!/usr/bin/env python3
"""当日の買い目リスト: python3 predict.py YYYY-MM-DD [ev_th=1.05] [odds_cap=12]"""
import sys, re, json, pickle, pandas as pd, numpy as np
from bs4 import BeautifulSoup
sys.path.insert(0, "/home/claude/keirin-model")
from collect import http
import features as F
from build import norm_name

def narabi_from_html(day, vel, rn):
    h = http(f"/keirin/athletes/{day}/{vel}/{rn}", json_=False)
    if not h: return ""
    s = BeautifulSoup(h, "lxml")
    for t in s.find_all("table"):
        if "周回予想" in t.get_text():
            inner = t.find("table"); cur, lines = [], []
            for td in (inner.find_all("td") if inner else []):
                sq = td.find("span", class_="square")
                if sq: cur.append(sq.get_text(strip=True))
                elif cur: lines.append("-".join(cur)); cur = []
            if cur: lines.append("-".join(cur))
            return "|".join(lines)
    return ""

def race_rows(day, vel, rn):
    ri = http("/api/keirin/race_info", dict(open_day=day, vel_code=vel, race_num=rn))
    od = http("/api/keirin/odds_per_race", dict(open_day=day, vel_code=vel, race_num=rn))
    if not ri or not ri.get("box") or not od: return None, None
    box, ath, pred, prog = ri["box"], ri["race_athletes"], ri.get("prediction") or {}, ri.get("race_program") or {}
    tan = {x["deme"]: float(x["normalize_rate"]) for x in od["odds"] if x["bet_type"] == "nirentan" and x["is_valid"] and x.get("normalize_rate")}
    inv = {k: 1 / v for k, v in tan.items() if 0 < v < 9999}; tot = sum(inv.values()) or 1
    win_imp = {}
    for k, v in inv.items():
        a = int(k.split("-")[0]); win_imp[a] = win_imp.get(a, 0) + v / tot
    marks = pred.get("marks") or []; pts = sorted([a["average_point"] for a in ath.values()], reverse=True)
    narabi = narabi_from_html(day, vel, rn)
    rows = []
    for a in ath.values():
        car = a["entry_num"]
        rows.append(dict(open_day=day, vel=vel, vel_name=box["vel_name"], race_num=rn, grade=box["open_grade_code"], day_str=box["spent_days_string"],
            night=box.get("night_race_type"), girls=box.get("is_girls"), event=prog.get("event_name"), distance=prog.get("distance"), n=len(ath),
            car=car, waku=a["waku_num"], name=norm_name(a["name"]), age=a["age"], cls=a["class_name"] + a["group_name"], point=a["average_point"] / 1000,
            point_rank=pts.index(a["average_point"]) + 1, win_rate=a["average_win"] / 10, rentai=a["average_rentai"] / 10, nige=a["nige_count"], sashi=a["sashi_count"],
            makuri=a["makuri_count"], mark=a["mark_count"], S=a["standing_count"], B=a["back_count"], leg=a["leg_quality"], c1=a["first_count"], c2=a["second_count"],
            c3=a["third_count"], cout=a["out_rank_count"], gear=a["gear_ratio"], pmark=marks[car - 1] if car - 1 < len(marks) else None,
            win_imp=win_imp.get(car), narabi=narabi, sale_to=box.get("sale_to_at_string"), start=box.get("race_start_at_string"), all_votes=ri.get("all_votes", {}).get("nirentan")))
    orows = [dict(open_day=day, vel=vel, race_num=rn, deme=k, odds=o, hit=0) for k, o in tan.items()]
    return pd.DataFrame(rows), pd.DataFrame(orows, columns=["open_day", "vel", "race_num", "deme", "odds", "hit"])

if __name__ == "__main__":
    day = sys.argv[1]; th = float(sys.argv[2]) if len(sys.argv) > 2 else 1.05; cap = float(sys.argv[3]) if len(sys.argv) > 3 else 12
    M = pickle.load(open("/home/claude/keirin-model/model.pkl", "rb")); F.CAT_LEVELS.update(M["cat_levels"])
    boxes = http("/api/keirin/boxes", dict(open_day=day)) or []
    dfs, ods = [], []
    for b in boxes:
        cb = b["current_box"]; vel = cb["vel_code"]
        for rn in range(1, 13):
            d, o = race_rows(day, vel, rn)
            if d is None: break
            dfs.append(d); ods.append(o)
    if not dfs: print("no races"); sys.exit()
    df = pd.concat(dfs); odf = pd.concat(ods)
    if odf.empty: print(f"{day}: {df.groupby(['vel','race_num']).ngroups} races scanned, no odds yet"); sys.exit()
    df["event_type"] = df.event.map(F.event_type)
    df["cls_s"] = df.cls.str.replace("Ｓ", "S").str.replace("Ａ", "A").str.replace("Ｌ", "L").str.replace("１", "1").str.replace("２", "2").str.replace("３", "3")
    df["gear"] = pd.to_numeric(df.gear, errors="coerce")
    tot = (df.nige + df.makuri + df.sashi + df.mark).replace(0, np.nan); df["jiriki_share"] = (df.nige + df.makuri) / tot
    df = F.line_feats(df)
    p = F.pair_table(df, odf); p = p[(p.odds < 150) & p.odds.notna()].copy()
    p["pr"] = M["model"].predict_proba(F.design(p))[:, 1]
    p["fair"] = 1 / p.pr; p["ev"] = p.pr * p.odds
    sel = p[(p.ev >= th) & (p.odds <= cap)].sort_values(["a_start", "a_vel_name", "race_num", "ev"], ascending=[True, True, True, False])
    out = sel[["vel", "a_vel_name", "race_num", "a_start", "a_sale_to", "deme", "a_name", "b_name", "odds", "fair", "pr", "ev", "a_narabi", "a_all_votes"]].copy()
    out["buy_if_odds_ge"] = (out.fair * 1.02).round(1)  # 購入時の下限は選別閾値(1.05)より緩い1.02
    out["fair"] = out.fair.round(1); out["pr"] = out.pr.round(3); out["ev"] = out.ev.round(2)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(f"{day}: {df.groupby(['vel','race_num']).ngroups} races scanned, {len(out)} candidates (EV>={th}, odds<={cap})")
    print(out.to_string(index=False))
    out.to_csv(f"/home/claude/keirin-model/picks_{day}.csv", index=False)
