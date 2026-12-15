"""Run evaluate.py over many (candidate, seed) jobs, 4 at a time, random order. Appends to a JSONL.
Usage: python3 -I run_batch.py <jobs.txt: 'path seed' per line> <out.jsonl> [parallel]"""
import sys, os, subprocess, json, random, tempfile, concurrent.futures as cf
H = os.path.dirname(os.path.abspath(__file__))
jobs = [l.split() for l in open(sys.argv[1]) if l.strip()]; out = sys.argv[2]; par = int(sys.argv[3]) if len(sys.argv) > 3 else 4
random.Random(7).shuffle(jobs)
def run(j):
    path, seed = j; fd, tmp = tempfile.mkstemp(suffix='.json'); os.close(fd)
    try:
        subprocess.run([sys.executable, '-I', os.path.join(H, 'evaluate.py'), path, seed, tmp, '30'], timeout=90, capture_output=True)
        r = json.load(open(tmp))
    except Exception as e:
        r = {'candidate': path, 'seed': int(seed), 'ok': False, 'error': f'harness: {type(e).__name__}'}
    r.pop('trace', None); os.remove(tmp); return r
with cf.ThreadPoolExecutor(par) as ex, open(out, 'a') as f:
    for r in ex.map(run, jobs): f.write(json.dumps(r) + '\n'); f.flush()
