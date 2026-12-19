#!/usr/bin/env python3
"""chariloto 競輪データ収集: 出走表(race_info) / 最終オッズ(odds_per_race) / 結果(HTML)"""
import json, sqlite3, sys, time, re, datetime as dt, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from bs4 import BeautifulSoup

DB = "/home/claude/keirin-model/keirin.db"
BASE = "https://www.chariloto.com"
HDR = {"X-Requested-With": "XMLHttpRequest",
       "User-Agent": "Mozilla/5.0 (research; contact via chat)"}

def http(path, q=None, json_=True, tries=3):
    u = BASE + path + ("?" + urllib.parse.urlencode(q) if q else "")
    for i in range(tries):
        try:
            r = urllib.request.Request(u, headers=HDR)
            with urllib.request.urlopen(r, timeout=40) as resp:
                b = resp.read()
            return json.loads(b) if json_ else b.decode("utf-8", "replace")
        except Exception as e:
            if i == tries - 1:
                print("FAIL", u, e, file=sys.stderr); return None
            time.sleep(2 * (i + 1))

def init(con):
    con.executescript("""
    CREATE TABLE IF NOT EXISTS boxes(open_day TEXT, vel_code TEXT, vel_name TEXT, grade TEXT,
        n_races INT, raw TEXT, PRIMARY KEY(open_day, vel_code));
    CREATE TABLE IF NOT EXISTS races(open_day TEXT, vel_code TEXT, race_num INT,
        race_info TEXT, odds TEXT, fetched_at TEXT, PRIMARY KEY(open_day, vel_code, race_num));
    CREATE TABLE IF NOT EXISTS results(open_day TEXT, vel_code TEXT, race_num INT,
        title TEXT, finish TEXT, payouts TEXT, narabi TEXT, PRIMARY KEY(open_day, vel_code, race_num));
    CREATE TABLE IF NOT EXISTS done_days(open_day TEXT PRIMARY KEY, n_boxes INT, n_races INT, at TEXT);
    """)

def parse_results(html):
    s = BeautifulSoup(html, "lxml")
    out = []
    for sec in s.select("section[id^=race]"):
        m = re.match(r"race(\d+)", sec.get("id", ""))
        if not m: continue
        rn = int(m.group(1))
        title = sec.find(["h2", "h3"])
        title = title.get_text(" ", strip=True) if title else ""
        finish = []
        tbl = sec.find("table")
        if tbl:
            for tr in tbl.select("tbody tr"):
                td = [x.get_text(" ", strip=True) for x in tr.find_all(["td", "th"])]
                if len(td) >= 6:
                    finish.append(td)
        # payouts: find text chunks
        txt = sec.get_text(" ", strip=True)
        pay = {}
        for key, pat in [("niwakufuku", r"2枠連 複 (.*?) 単"), ("niwakutan", r"2枠連 複 .*? 単 (.*?) 2車連"),
                         ("nirenfuku", r"2車連 複 (.*?) 単"), ("nirentan", r"2車連 複 .*? 単 (.*?) 3連勝"),
                         ("sanrenfuku", r"3連勝 複 (.*?) 単"), ("sanrentan", r"3連勝 複 .*? 単 (.*?) ワイド"),
                         ("wide", r"ワイド (.*?) ページTOP")]:
            mm = re.search(pat, txt)
            if mm: pay[key] = mm.group(1).strip()
        lines, cur = [], []
        for t in sec.find_all("table"):
            if "周回予想" in t.get_text():
                inner = t.find("table")
                for td in (inner.find_all("td") if inner else []):
                    sq = td.find("span", class_="square")
                    if sq: cur.append(sq.get_text(strip=True))
                    elif cur: lines.append("-".join(cur)); cur = []
                if cur: lines.append("-".join(cur)); cur = []
                break
        out.append(dict(race_num=rn, title=title, finish=finish, payouts=pay, narabi="|".join(lines)))
    return out

def fetch_race(day, vel, rn):
    ri = http("/api/keirin/race_info", dict(open_day=day, vel_code=vel, race_num=rn))
    od = http("/api/keirin/odds_per_race", dict(open_day=day, vel_code=vel, race_num=rn))
    return (day, vel, rn, json.dumps(ri, ensure_ascii=False) if ri else None,
            json.dumps(od, ensure_ascii=False) if od else None)

def collect_day(day, con, workers=5):
    boxes = http("/api/keirin/boxes", dict(open_day=day))
    if not boxes: return 0, 0
    jobs = []
    for b in boxes:
        cb = b["current_box"]
        vel, n = cb["vel_code"], cb["race_num"] or 12
        con.execute("INSERT OR REPLACE INTO boxes VALUES(?,?,?,?,?,?)",
                    (day, vel, cb["vel_name"], cb["open_grade_code"], n, json.dumps(b, ensure_ascii=False)))
        have = {r[0] for r in con.execute("SELECT race_num FROM races WHERE open_day=? AND vel_code=? AND race_info IS NOT NULL AND odds IS NOT NULL", (day, vel))}
        jobs += [(day, vel, rn) for rn in range(1, n + 1) if rn not in have]
        # results page
        if not con.execute("SELECT 1 FROM results WHERE open_day=? AND vel_code=?", (day, vel)).fetchone():
            html = http(f"/keirin/results/{vel}/{day}", json_=False)
            if html:
                for r in parse_results(html):
                    con.execute("INSERT OR REPLACE INTO results VALUES(?,?,?,?,?,?,?)",
                                (day, vel, r["race_num"], r["title"], json.dumps(r["finish"], ensure_ascii=False),
                                 json.dumps(r["payouts"], ensure_ascii=False), r["narabi"]))
    con.commit()
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for day_, vel, rn, ri, od in ex.map(lambda j: fetch_race(*j), jobs):
            if ri and '"box": null' not in ri[:40]:
                con.execute("INSERT OR REPLACE INTO races VALUES(?,?,?,?,?,?)",
                            (day_, vel, rn, ri, od, dt.datetime.now().isoformat()))
                done += 1
    con.execute("INSERT OR REPLACE INTO done_days VALUES(?,?,?,?)", (day, len(boxes), done, dt.datetime.now().isoformat()))
    con.commit()
    return len(boxes), done

if __name__ == "__main__":
    start, end = sys.argv[1], sys.argv[2]  # YYYY-MM-DD inclusive, walks backwards from end
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 560  # seconds
    t0 = time.time()
    con = sqlite3.connect(DB, timeout=60); init(con)
    d = dt.date.fromisoformat(end); s = dt.date.fromisoformat(start)
    while d >= s and time.time() - t0 < budget:
        day = d.isoformat()
        if con.execute("SELECT 1 FROM done_days WHERE open_day=?", (day,)).fetchone():
            d -= dt.timedelta(days=1); continue
        nb, nr = collect_day(day, con)
        print(f"{day}: {nb} venues, {nr} races ({time.time()-t0:.0f}s)", flush=True)
        d -= dt.timedelta(days=1)
    n = con.execute("SELECT count(*) FROM races").fetchone()[0]
    print("TOTAL races in db:", n)
