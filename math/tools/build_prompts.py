import json, re, os, hashlib
ROOT='./math'
reg=json.load(open('./profiles/registry.json'))['versions']
areas={}
for blk in re.split(r'\n(?=## AREA )', open(f'{ROOT}/context/areas.md').read()):
    m=re.match(r'## AREA (\w): (.*)\n(.*)', blk.strip(), re.S)
    areas[m.group(1)]=(m.group(2).strip(), m.group(3).strip())
design=[('A','S1'),('A','S4'),('A','P'),('B','S2'),('B','S5'),('B','P'),('C','S3'),('C','S6'),('C','P'),
        ('D','S2'),('D','S4'),('D','P'),('E','S6'),('E','S1'),('E','P'),('F','S3'),('F','S5'),('F','P')]
ids=['m%02d'%i for i in [17,42,8,63,29,51,5,36,74,22,88,13,47,91,60,3,79,34]]
T=open(f'{ROOT}/tools/task_prompt.md').read()
amap={}
os.makedirs(f'{ROOT}/ledger/prompts',exist_ok=True)
for aid,(area,prof) in zip(ids,design):
    pv=prof+'.v1'; ptext=reg[pv]['text']
    block=('METHOD PROFILE\n'+ptext+'\n\n') if ptext else ''
    out=f'{ROOT}/agents/{aid}'; os.makedirs(out,exist_ok=True)
    p=T.replace('{PROFILE_BLOCK}',block).replace('{AREA_CODE}',area).replace('{AREA_TITLE}',areas[area][0]).replace('{AREA_TEXT}',areas[area][1]).replace('{OUTDIR}',out).replace('{AGENT}',aid)
    open(f'{ROOT}/ledger/prompts/{aid}_r1.md','w').write(p)
    amap[aid]={'area':area,'profile':prof,'profile_version':pv,'profile_name':reg[pv]['name'],'model':'claude-fable-5-2','round':1,
               'prompt_sha':hashlib.sha256(p.encode()).hexdigest()[:12],'prompt_words':len(p.split())}
json.dump(amap,open(f'{ROOT}/ledger/agent_map.json','w'),indent=1)
print(len(amap)); print(open(f'{ROOT}/ledger/prompts/m17_r1.md').read())
