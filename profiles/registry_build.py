"""Build the profile registry: every distinct profile text gets a version id (CODE.vN) and a hash.
Scans each lab's prompts, extracts the METHOD PROFILE block (empty for plain), and stamps
profile_version onto each lab's ledger/attempts.jsonl. Usage: python3 -I registry_build.py"""
import json, os, re, hashlib, glob
ROOT = '.'
LABS = [('lab1', f'{ROOT}/lab', f'{ROOT}/lab/ledger/agent_map.json'),
        ('lab2', f'{ROOT}/lab2', f'{ROOT}/lab2/ledger/agent_map.json')]
NAMES = {'S1': 'Einstein', 'S2': 'Newton', 'S3': 'Darwin', 'S4': 'Feynman', 'S5': 'Faraday', 'S6': 'Noether',
         'C1': 'Hotel manager', 'C2': 'Sports coach', 'C3': 'Retail merchandiser', 'C4': 'Civil engineer',
         'C5': 'Accountant', 'C6': 'Gardener', 'K': 'Discoverer habits, no names', 'Q': 'Question one assumption only',
         'P': 'Plain, no profile'}
REG = f'{ROOT}/profiles/registry.json'

def code(p): return 'P' if p.startswith('P') else p
def block(text):
    m = re.search(r'METHOD PROFILE\n(.*?)\n\nPROBLEM', text, re.S)
    return m.group(1).strip() if m else ''

reg = json.load(open(REG)) if os.path.exists(REG) else {'versions': {}}
by_hash = {v['sha']: k for k, v in reg['versions'].items()}
stamp = {}
for lab, d, mp in LABS:
    if not os.path.exists(mp): continue
    amap = json.load(open(mp))
    for f in sorted(glob.glob(f'{d}/ledger/prompts/*_r*.md')):
        aid, rnd = re.match(r'(\w+?)_r(\d)\.md', os.path.basename(f)).groups()
        if aid not in amap: continue
        c = code(amap[aid]['profile']); b = block(open(f).read())
        sha = hashlib.sha256((c + '\n' + b).encode()).hexdigest()[:10]
        if sha not in by_hash:
            n = 1 + sum(1 for k in reg['versions'] if k.split('.')[0] == c)
            vid = f'{c}.v{n}'; by_hash[sha] = vid
            reg['versions'][vid] = {'code': c, 'name': NAMES.get(c, c), 'sha': sha, 'first_seen': f'{lab} r{rnd}', 'text': b}
        stamp[(lab, aid, int(rnd))] = by_hash[sha]
json.dump(reg, open(REG, 'w'), indent=1)
for lab, d, mp in LABS:
    led = f'{d}/ledger/attempts.jsonl'
    if not os.path.exists(led): continue
    rows = [json.loads(l) for l in open(led)]
    for r in rows: r['profile_version'] = stamp.get((lab, r['agent'], int(r['round'])), 'unknown')
    with open(led, 'w') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
    print(lab, len(rows), 'rows stamped;', sum(r['profile_version'] == 'unknown' for r in rows), 'unknown')
for k, v in reg['versions'].items(): print(k, v['sha'], v['first_seen'], len(v['text']))
