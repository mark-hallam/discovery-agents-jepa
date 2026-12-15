import json, sys, collections, statistics as st
m = json.load(open('/tmp/lab_secret/agent_map.json'))
rows = [json.loads(l) for l in open(sys.argv[1])]
by = collections.defaultdict(list)
for r in rows: by[r['candidate'].split('/lab/')[1]].append(r)
out = []
for c, rs in by.items():
    parts = c.split('/'); a = parts[2] if parts[0] == 'candidates' else 'baseline'
    arm = m[a]['arm'] if a in m else 'baseline'
    ok = [r for r in rs if r['ok']]
    fs = st.mean(r['fewshot10'] for r in ok) if len(ok) == len(rs) else None
    out.append(dict(cand=c, arm=arm, prof=m.get(a, {}).get('profile', '-'), n=len(rs), few10=fs,
        full=st.mean(r['full'] for r in ok) if ok and fs else None, rank=st.mean(r['eff_rank'] for r in ok) if ok and fs else None,
        t=max((r.get('train_s', 0) for r in rs), default=0), err=[r.get('error') for r in rs if not r['ok']][:1]))
out.sort(key=lambda x: -(x['few10'] or 0))
for o in out: print(f"{o['arm'][:5]:5} {o['prof']:3} {o['cand'].split('/')[-1]:14} few10={o['few10'] if o['few10'] is None else round(o['few10'],4)} full={o['full'] and round(o['full'],3)} rank={o['rank'] and round(o['rank'],1)} t={o['t']} {o['err'] or ''}")
json.dump(out, open(sys.argv[2], 'w'), indent=1)
