import json,glob,os,hashlib,datetime
B='./math'
rec=json.load(open(f'{B}/ledger/r1_recheck.json'))
clusters=json.load(open(f'{B}/ledger/clusters.json'))
jobs=json.load(open(f'{B}/ledger/verify_jobs.json'))
amap=json.load(open(f'{B}/ledger/agent_map.json'))
res2cl={m:c for c,v in clusters.items() for m in v['members']}
# actual model per job (Fable limit hit mid-stage)
actual={}
for j in jobs:
    key=(j['kind'],j.get('agent'),j.get('result'),j.get('cluster'),j['model'])
    actual[key]=j['model']
OPUS_PRIORART={'C5','C6','C7','C8','C9','C10','C11'}
def sha(p):
    return hashlib.sha256(open(p,'rb').read()).hexdigest() if os.path.exists(p) else None
att=[]
ts=datetime.datetime.utcnow().isoformat()+'Z'
# discovery attempts
for a in sorted({r['agent'] for r in rec}|set(x if isinstance(x,str) else x.get('agent') for x in (amap if isinstance(amap,list) else amap.keys()))):
    rs=[r for r in rec if r['agent']==a]
    ideas=f'{B}/agents/{a}/ideas.json'
    idj=json.load(open(ideas)) if os.path.exists(ideas) else {}
    info=rs[0] if rs else {}
    att.append(dict(kind='discovery_agent',agent=a,area=info.get('area'),profile=info.get('profile'),profile_version=info.get('profile_version'),model='claude-fable-5-2',round=1,results=[r['result'] for r in rs],ideas_considered=idj.get('ideas_considered'),ideas_discarded=idj.get('ideas_discarded')))
# results
ver={}
for r in rec:
    rid=f"{r['agent']}/{r['result']}"
    refs=[]
    for d in sorted(glob.glob(f"{B}/referees/{r['agent']}_{r['result']}_ref*")):
        vf=f'{d}/verdict.json'
        name=os.path.basename(d)
        mdl='opus' if name.endswith('refO') else 'fable'
        if os.path.exists(vf):
            v=json.load(open(vf))
            refs.append(dict(referee=name,model=mdl,overall=v.get('overall'),narrowed=v.get('narrowed_statement'),parts=v.get('parts'),reason=v.get('one_line_reason'),sha256=sha(vf)))
            att.append(dict(kind='referee',result=rid,referee=name,model={'opus':'claude-opus-5-5','fable':'claude-fable-5-2'}[mdl],outcome=v.get('overall'),verdict_sha256=sha(vf)))
        else:
            att.append(dict(kind='referee',result=rid,referee=name,model='claude-fable-5-2',outcome='ABORTED: Fable usage limit hit mid-run; rerun on Opus',verdict_sha256=None))
    c=res2cl[rid]
    ver[rid]=dict(cluster=c,profile=r['profile'],profile_version=r['profile_version'],area=r['area'],title=r['title'],coq_recheck=r['coq_recheck'],check_recheck=r['check_recheck'],coq_covers=r['coq_covers'],referees=refs,
      referee_overall=('FAIL' if any(x['overall']=='FAIL' for x in refs) else 'PASS_NARROWED' if any(x['overall']=='PASS_NARROWED' for x in refs) else 'PASS'))
pa={}
for c in clusters:
    f=f'{B}/priorart/{c}/prior_art.json'
    v=json.load(open(f))
    subs=[dict(claim=s.get('claim'),verdict=s.get('verdict'),reason=s.get('reason'),nearest=[n.get('title') for n in s.get('nearest_sources',[])][:3]) for s in v['sub_claims']]
    pa[c]=dict(title=clusters[c]['title'],members=clusters[c]['members'],sub_claims=subs,could_not_open=v.get('could_not_open'),search_limits=v.get('search_limits'))
    att.append(dict(kind='prior_art',cluster=c,model='claude-opus-5-5' if c in OPUS_PRIORART else 'claude-fable-5-2',outcome={k:sum(1 for s in subs if s['verdict']==k) for k in ['KNOWN','PARTLY_KNOWN','NOT_FOUND']},sha256=sha(f)))
for a in att: a['logged_at']=ts
with open(f'{B}/ledger/attempts.jsonl','w') as fh:
    for a in att: fh.write(json.dumps(a)+'\n')
json.dump(dict(results=ver,prior_art=pa),open(f'{B}/ledger/verify_results.json','w'),indent=1)
# scoreboard
sb={}
for rid,v in ver.items():
    arm='plain' if v['profile'].startswith('P') else 'scientist'
    for key in (v['profile_version'],'ARM:'+arm):
        s=sb.setdefault(key,dict(results=0,referee_pass=0,narrowed=0,fail=0,clusters=set(),agents=set()))
        s['results']+=1; s['agents'].add(rid.split('/')[0]); s['clusters'].add(v['cluster'])
        s[{'PASS':'referee_pass','PASS_NARROWED':'narrowed','FAIL':'fail'}[v['referee_overall']]]+=1
for s in sb.values(): s['clusters']=sorted(s['clusters']); s['agents']=sorted(s['agents'])
json.dump(sb,open(f'{B}/ledger/scoreboard_math_r1.json','w'),indent=1)
for k,s in sorted(sb.items()): print(k,s)
print(len(att),'attempt rows')
