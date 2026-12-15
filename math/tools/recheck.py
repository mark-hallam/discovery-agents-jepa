import json, os, subprocess, glob, re, time
ROOT='./math'; amap=json.load(open(f'{ROOT}/ledger/agent_map.json'))
rows=[]
for aid in amap:
    d=f'{ROOT}/agents/{aid}'
    try: summ=json.load(open(f'{d}/summary.json'))
    except Exception as e: summ={'results':[],'error':str(e)}
    sres={r.get('id'):r for r in summ.get('results',[])}
    for md in sorted(glob.glob(f'{d}/R[0-9].md')):
        rid=os.path.basename(md)[:-3]; row={'agent':aid,'result':rid,**{k:amap[aid][k] for k in ('area','profile','profile_version','profile_name','model','round')}}
        s=sres.get(rid,{})
        for k in ('title','claim_type','statement_one_line','coq_covers','coq_gap','closest_prior_art','confidence_true','confidence_new','coq_main_theorems'): row[k]=s.get(k)
        v=f'{d}/{rid}.v'
        if os.path.exists(v):
            t=time.time(); p=subprocess.run(['python3',f'{ROOT}/tools/verify_coq.py',v],capture_output=True,text=True)
            row['coq_recheck']='PASS' if p.returncode==0 and 'VERDICT: PASS' in p.stdout else 'FAIL'
            row['coq_seconds']=round(time.time()-t,1); open(f'{d}/{rid}.coq_recheck.txt','w').write(p.stdout+p.stderr)
            row['coq_lines']=sum(1 for _ in open(v))
        else: row['coq_recheck']='MISSING'
        c=f'{d}/{rid}_check.py'
        if os.path.exists(c):
            t=time.time()
            try:
                p=subprocess.run(['python3','-I',c],capture_output=True,text=True,timeout=300,cwd='/tmp')
                row['check_recheck']='PASS' if p.returncode==0 and 'CHECK PASS' in p.stdout else 'FAIL'
                open(f'{d}/{rid}.check_recheck.txt','w').write(p.stdout[-5000:]+p.stderr[-3000:])
            except subprocess.TimeoutExpired: row['check_recheck']='TIMEOUT'
            row['check_seconds']=round(time.time()-t,1)
        else: row['check_recheck']='MISSING'
        rows.append(row); print(aid,rid,row['area'],row['profile'],row['coq_recheck'],row.get('coq_seconds'),row['check_recheck'],row.get('check_seconds'),'|',(row['title'] or '')[:90],flush=True)
    row0={'agent':aid,'ideas_considered':summ.get('ideas_considered'),'ideas_discarded':summ.get('ideas_discarded')}
    json.dump(row0,open(f'{d}/ideas.json','w'))
json.dump(rows,open(f'{ROOT}/ledger/r1_recheck.json','w'),indent=1)
print(len(rows))
