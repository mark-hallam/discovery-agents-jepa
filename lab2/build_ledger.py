"""Build the full run ledger: one row per candidate (attempt) with arm, profile,
round, idea, tags, blind-coded family/novelty/flags, screen and confirm scores.
Usage: python3 -I build_ledger.py <agent_map.json> <screen_r1> <screen_r2> <confirm> <out.jsonl> <out_confirm.json>
"""
import json, sys, os, glob, re, hashlib, statistics as st
from math import sqrt

LAB = "./lab2"
MODEL = "claude-fable-5-2"
LOST = {"b521": "r1 stopped by Fable 5.2 safeguards before writing", "b255": "r1 stopped by Fable 5.2 safeguards before writing"}
PCA16 = 0.8668
T4 = 2.776  # t(0.975, df=4)

amap = json.load(open(sys.argv[1]))
def load(p):
    rows = []
    for line in open(p):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows
screen = load(sys.argv[2]) + load(sys.argv[3])
confirm = load(sys.argv[4])
fam = {}
for fp in sorted(glob.glob(f"{LAB}/ledger/coding/families_r?.jsonl")):
    fam.update({os.path.basename(r["file"]): r for r in load(fp)})

def by_cand(rows):
    d = {}
    for r in rows:
        d.setdefault(os.path.basename(r["candidate"]), []).append(r)
    return d
scr, conf = by_cand(screen), by_cand(confirm)

def stats(rs):
    v = [r["fewshot10"] if r.get("ok") else 0.0 for r in rs]
    if not v:
        return None
    m = sum(v) / len(v)
    sd = st.stdev(v) if len(v) > 1 else 0.0
    out = {"n": len(v), "mean": round(m, 4), "sd": round(sd, 4), "scores": [round(x, 4) for x in v]}
    if len(v) >= 2:
        half = T4 * sd / sqrt(len(v)) if len(v) == 5 else None
        if half is not None:
            out["ci95"] = [round(m - half, 4), round(m + half, 4)]
    for k in ("full", "knn5", "eff_rank", "fewshot2"):
        vals = [r[k] for r in rs if r.get("ok") and k in r]
        if vals:
            out[k] = round(sum(vals) / len(vals), 4)
    return out

rows = []
for path in sorted(glob.glob(f"{LAB}/candidates/r*/b*/b*_r*_c*.py")):
    b = os.path.basename(path)
    aid, rnd, c = re.match(r"(b\d+)_r(\d)_c(\d)\.py", b).groups()
    head = open(path).read().splitlines()[:6]
    idea = next((l[7:].strip() for l in head if l.startswith("# IDEA:")), "")
    tags = next((l[7:].strip() for l in head if l.startswith("# TAGS:")), "")
    f = fam.get(b, {})
    a = amap[aid]
    row = {
        "candidate": b, "agent": aid, "lab": "lab2", "model": MODEL, "arm": a["arm"], "pod": a["pod"], "profile": a["profile"],
        "round": int(rnd), "slot": int(c), "prompt": f"ledger/prompts/{aid}_r{rnd}.md",
        "prompt_sha": hashlib.sha256(open(f"{LAB}/ledger/prompts/{aid}_r{rnd}.md", "rb").read()).hexdigest()[:12],
        "code_sha": hashlib.sha256(open(path, "rb").read()).hexdigest()[:12],
        "idea": idea, "tags": tags, "family": f.get("family"), "components": f.get("components"), "novelty": f.get("novelty"),
        "novelty_map": f.get("novelty_map"), "map_ref": f.get("map_ref", ""),
        "rule_flags": f.get("rule_flags", ""), "screen": stats(scr.get(b, [])),
        "confirm": stats(conf.get(b, [])),
    }
    cf = row["confirm"]
    row["verified_find"] = bool(cf and "ci95" in cf and cf["ci95"][0] > PCA16 and not row["rule_flags"])
    rows.append(row)

with open(sys.argv[5], "w") as fo:
    for r in rows:
        fo.write(json.dumps(r) + "\n")

cout = {"pca16": PCA16, "model": MODEL, "lost_agents": LOST, "baseline": stats(conf.get("baseline.py", [])), "candidates": []}
for r in rows:
    if r["confirm"]:
        cout["candidates"].append({k: r[k] for k in ("candidate", "arm", "profile", "family", "rule_flags", "verified_find")} | {"screen": r["screen"]["mean"], "confirm": r["confirm"]})
cout["candidates"].sort(key=lambda x: -x["confirm"]["mean"])
for arm in ("scientist", "core", "question", "plain"):
    n = sum(1 for r in rows if r["arm"] == arm)
    v = sum(1 for r in rows if r["arm"] == arm and r["verified_find"])
    cout[f"{arm}_attempts"] = n
    cout[f"{arm}_verified"] = v
json.dump(cout, open(sys.argv[6], "w"), indent=1)
print(json.dumps({k: v for k, v in cout.items() if k != "candidates"}, indent=1))
for c in cout["candidates"]:
    cf = c["confirm"]
    print(f'{c["candidate"]:16s} {c["arm"]:9s} {c["profile"]:3s} screen {c["screen"]:.3f} conf {cf["mean"]:.3f} ci {cf.get("ci95")} full {cf.get("full")} verified {c["verified_find"]} {c["rule_flags"][:30]}')
