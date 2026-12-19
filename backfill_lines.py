import sqlite3, sys, time, json
sys.path.insert(0,'/home/claude/keirin-model')
from collect import http, parse_results, DB
con=sqlite3.connect(DB, timeout=60)
todo=con.execute("SELECT DISTINCT open_day, vel_code FROM results WHERE narabi NOT LIKE '%|%' AND narabi NOT LIKE '%-%'").fetchall()
print(len(todo),"venue-days to backfill")
for i,(d,v) in enumerate(todo):
    html=http(f"/keirin/results/{v}/{d}", json_=False)
    if not html: continue
    for r in parse_results(html):
        con.execute("UPDATE results SET narabi=?, title=? WHERE open_day=? AND vel_code=? AND race_num=?",(r['narabi'],r['title'],d,v,r['race_num']))
    con.commit()
    if i%50==0: print(i, d, v, r['narabi'], flush=True)
print("done")
