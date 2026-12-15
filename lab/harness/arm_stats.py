import json, statistics as st, collections, random
m = json.load(open('/tmp/lab_secret/agent_map.json'))
fam = {json.loads(l)['file'].split('/lab/')[1]: json.loads(l) for l in open('ledger/coding/families.jsonl')}
rows = []
for rnd in (1, 2):
    for s in json.load(open(f'/tmp/lab_secret/screen_r{rnd}_summary.json')):
        if s['arm'] == 'baseline': continue
        f = fam[s['cand']]; rows.append(dict(s, rnd=rnd, family=f['family'], novelty=f['novelty'], flag=bool(f['rule_flags'])))
PCA, BASE = 0.867, 0.7956
def stats(rs):
    sc = [r['few10'] or 0 for r in rs]
    return dict(n=len(rs), mean=round(st.mean(sc), 3), median=round(st.median(sc), 3), best=round(max(sc), 3),
                above_pca=sum(x > PCA for x in sc), above_base=sum(x > BASE for x in sc), broken=sum(x < BASE - 0.05 for x in sc),
                sd=round(st.pstdev(sc), 3), families=len({r['family'] for r in rs}), novelty=round(st.mean(r['novelty'] for r in rs), 2),
                novel2=sum(r['novelty'] == 2 for r in rs))
out = {}
for arm in ('plain', 'scientist', 'control'):
    for rnd in (1, 2, 'all'):
        rs = [r for r in rows if r['arm'] == arm and (rnd == 'all' or r['rnd'] == rnd)]
        out[f'{arm}_r{rnd}'] = stats(rs); print(arm, rnd, out[f'{arm}_r{rnd}'])
# permutation test: agents shuffled across arms (agent = unit), stat = scientist above-PCA count minus mean of others
agents = collections.defaultdict(list)
for r in rows: agents[r['cand'].split('/')[2]].append(r)
def stat(assign):
    c = {a: sum((r['few10'] or 0) > PCA for aid in ids for r in agents[aid]) for a, ids in assign.items()}
    return c['scientist'] - (c['plain'] + c['control']) / 2
true = {a: [k for k in agents if m[k]['arm'] == a] for a in ('plain', 'scientist', 'control')}
obs = stat(true); ks = list(agents); rng = random.Random(1); ge = 0; N = 20000
for _ in range(N):
    rng.shuffle(ks); perm = {'plain': ks[:6], 'scientist': ks[6:12], 'control': ks[12:]}
    ge += stat(perm) >= obs
print('perm test above-PCA count, scientist vs others: obs', obs, 'p =', ge / N)
# mean score permutation
def stat2(assign):
    mm = {a: st.mean((r['few10'] or 0) for aid in ids for r in agents[aid]) for a, ids in assign.items()}
    return mm['scientist'] - (mm['plain'] + mm['control']) / 2
obs2 = stat2(true); ge = 0
for _ in range(N):
    rng.shuffle(ks); perm = {'plain': ks[:6], 'scientist': ks[6:12], 'control': ks[12:]}
    ge += stat2(perm) >= obs2
print('perm test mean score: obs', round(obs2, 4), 'p =', ge / N)
json.dump(dict(stats=out, rows=rows), open('ledger/arm_stats.json', 'w'), indent=1)
