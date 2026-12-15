import json, os
ROOT='./math'
clusters={
 'C1':('Floor and minimiser of population SIGReg on a k-dimensional subspace',[('m17','R1'),('m42','R1'),('m08','R1')],
   'LeJEPA (arXiv 2511.08544) theory sections; LocaLeJEPA (arXiv 2610.28458); UR-JEPA (2026); "Limits of SIGReg" (NeurIPS 2026, possibly arXiv 2611.31216); Bondesson generalized gamma convolutions; Gaussian scale mixtures as projections; Cramer-Wold and sliced distances on subspaces'),
 'C2':('Exact collapse threshold of LeJEPA with population SIGReg (constant sqrt(2 pi)(1 - 2^(-3/2)))',[('m63','R1'),('m29','R1'),('m51','R1'),('m79','R1'),('m34','R1')],
   'LeJEPA (arXiv 2511.08544) bounded loss/gradient results; "Limits of SIGReg" (NeurIPS 2026, possibly arXiv 2611.31216); "Drive vs Decay" (NeurIPS 2026); an ICML 2026 paper on BHEP or SIGReg training dynamics; early-collapse bound (ICLR 2026 workshop); SADL (arXiv 2611.21596); C-JEPA'),
 'C3':('Per-direction drop rule, rank bound, and competing-directions counterexample for linear LeJEPA',[('m63','R2'),('m51','R2')],
   '"Drive vs Decay" (NeurIPS 2026) per-mode stability ratio; "Limits of SIGReg" (arXiv 2611.31216) rank-r results; Jing et al. 2022 dimensional collapse; Tian et al. 2021'),
 'C4':('Expected finite-batch SIGReg and the batch-size-1 collapse result',[('m29','R2')],
   'LeJEPA (arXiv 2511.08544) finite-sample/bias analysis of Epps-Pulley; V-statistic bias of characteristic-function tests; Baringhaus-Henze; "Limits of SIGReg"'),
 'C5':('Scale law and scale/shape factorisation of population SIGReg on Gaussian embeddings; ranking reversal under rescaling',[('m05','R1'),('m74','R1')],
   '"Limits of SIGReg" (NeurIPS 2026; arXiv 2611.31216, including its Proposition B.1 and the 162x rescaling claim); LeJEPA (arXiv 2511.08544)'),
 'C6':('Whitened SIGReg as a monotone function of probe accuracy in a two-class Gaussian model; d^-4 blindness to class structure',[('m36','R1'),('m74','R2')],
   '"Limits of SIGReg" (NeurIPS 2026; arXiv 2611.31216); LeJEPA claim that loss tracks probe accuracy; power of BHEP/Epps-Pulley tests against mixture alternatives in high dimension; sliced tests curse of dimensionality'),
 'C7':('Global minimisers of linear JEPA with a coding-rate (log det) or moments-only regulariser: reverse water-filling on canonical-correlation modes; contrast with PCA',[('m22','R1'),('m88','R1'),('m13','R1')],
   'MCR2 (Yu et al. 2020) and its optimality theorems; TCR / EMP-SSL; Balestriero and LeCun 2022 (VICReg/Barlow Twins spectral embedding); linear SSL and CCA literature; Van Assel et al. (arXiv 2505.12477); Littwin et al. (arXiv 2407.03475); reverse water-filling in rate-distortion; slow feature analysis; "Drive vs Decay"'),
 'C8':('Virial identity at stationary points of covariance-regularised JEPA with a free linear output layer',[('m22','R2')],
   'scale-invariance / Euler homogeneity identities in SSL theory; Tian et al. 2021; Barlow Twins and VICReg stationarity conditions; MCR2'),
 'C9':('A learned linear predictor makes complete collapse a non-global local minimum (coding rate or VICReg-type regulariser)',[('m13','R2')],
   '"Drive vs Decay" (NeurIPS 2026); Tian et al. 2021 (BYOL/SimSiam predictor dynamics, DirectPred); early-collapse bound (ICLR 2026 workshop); C-JEPA; Littwin et al.'),
 'C10':('Exact solution of scalar population LeJEPA on a binary latent: collapse threshold and optimal variance (6/7) ln 2',[('m47','R1'),('m91','R1'),('m60','R1')],
   'Klindt, LeCun, Balestriero (arXiv 2605.26379) non-Gaussian results; "Limits of SIGReg" (arXiv 2611.31216); LeJEPA; UR-JEPA; Epps-Pulley statistic for two-point or Rademacher laws'),
 'C11':('Innovation trade-off: shared-encoder whitened linear JEPA keeps unpredictable directions; delay-line example with loss sin^2(pi/(n+1))',[('m03','R1')],
   'numerical radius of the shift operator; TICA / slow feature analysis symmetrisation; Koopman JEPA (arXiv 2511.09783); VJEPA (arXiv 2601.14354); Littwin et al.; linear predictive SSL with shared encoder'),
}
refs={('m17','R1'):'F',('m42','R1'):'O',('m08','R1'):'F',('m63','R1'):'O',('m29','R1'):'F',('m51','R1'):'O',('m79','R1'):'F',('m34','R1'):'O',
 ('m63','R2'):'F',('m51','R2'):'O',('m29','R2'):'FO',('m05','R1'):'O',('m74','R1'):'F',('m36','R1'):'F',('m74','R2'):'O',
 ('m22','R1'):'O',('m88','R1'):'F',('m13','R1'):'O',('m22','R2'):'FO',('m13','R2'):'FO',('m47','R1'):'F',('m91','R1'):'O',('m60','R1'):'F',('m03','R1'):'FO'}
RT=open(f'{ROOT}/tools/referee_prompt.md').read(); PT=open(f'{ROOT}/tools/priorart_prompt.md').read()
jobs=[]; os.makedirs(f'{ROOT}/ledger/prompts',exist_ok=True)
for (a,r),ms in refs.items():
    for m in ms:
        ref=f'ref{m}'; out=f'{ROOT}/referees/{a}_{r}_{ref}'; p=RT.replace('{AGENT}',a).replace('{RID}',r).replace('{OUT}',out).replace('{REF}',ref)
        f=f'{ROOT}/ledger/prompts/referee_{a}_{r}_{ref}.md'; open(f,'w').write(p)
        jobs.append({'kind':'referee','agent':a,'result':r,'model':'fable' if m=='F' else 'opus','prompt_file':f,'out':out})
for cid,(t,members,leads) in clusters.items():
    out=f'{ROOT}/priorart/{cid}'; files=', '.join(f'./math/agents/{a}/{r}.md' for a,r in members)
    p=PT.replace('{CID}',cid).replace('{CTITLE}',t).replace('{FILES}',files).replace('{LEADS}',leads).replace('{OUT}',out)
    f=f'{ROOT}/ledger/prompts/priorart_{cid}.md'; open(f,'w').write(p)
    jobs.append({'kind':'priorart','cluster':cid,'model':'fable','prompt_file':f,'out':out})
json.dump(jobs,open(f'{ROOT}/ledger/verify_jobs.json','w'),indent=1)
json.dump({c:{'title':t,'members':[f'{a}/{r}' for a,r in m]} for c,(t,m,l) in clusters.items()},open(f'{ROOT}/ledger/clusters.json','w'),indent=1)
print(len(jobs)); [print(j['kind'],j.get('agent',''),j.get('result',''),j.get('cluster',''),j['model'],os.path.basename(j['prompt_file'])) for j in jobs]
