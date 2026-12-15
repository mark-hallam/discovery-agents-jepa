#!/usr/bin/env python3
"""Usage: verify_coq.py FILE.v
Compiles FILE.v in a clean temp dir with coqc, rejects escape hatches, and prints the exact
statement and axiom dependencies of every theorem named on the '(* MAIN: thm1 thm2 *)' line.
Exit 0 and 'VERDICT: PASS' only if everything compiles and only standard-library axioms are used."""
import sys, re, os, subprocess, tempfile, shutil
WHITELIST = re.compile(r'^(ClassicalDedekindReals\.sig_forall_dec|ClassicalDedekindReals\.sig_not_dec|'
    r'FunctionalExtensionality\.functional_extensionality_dep|Classical_Prop\.classic|'
    r'ClassicalEpsilon\.constructive_indefinite_description|IndefiniteDescription\.constructive_indefinite_description|'
    r'ProofIrrelevance\.proof_irrelevance|PropExtensionality\.propositional_extensionality|'
    r'Eqdep\.Eq_rect_eq\.eq_rect_eq|JMeq\.JMeq_eq|Epsilon\.epsilon_statement|ClassicalUniqueChoice\.dependent_unique_choice|'
    r'PrimInt63\..*|PrimFloat\..*|Uint63\..*|Uint63Axioms\..*|FloatAxioms\..*|Sint63\..*)$')
FORBID = re.compile(r'\b(Admitted|admit|Axiom|Axioms|Parameter|Parameters|Conjecture|Conjectures|bypass_check|'
    r'Guard Checking|Universe Checking|Positivity Checking|Declare ML Module|Extraction|Redirect|Load|Drop)\b')
def strip_comments(s):
    out=[];depth=0;i=0
    while i<len(s):
        if s.startswith('(*',i): depth+=1;i+=2;continue
        if s.startswith('*)',i) and depth>0: depth-=1;i+=2;continue
        if depth==0: out.append(s[i])
        elif s[i]=='\n': out.append('\n')
        i+=1
    return ''.join(out)
def main():
    f=os.path.realpath(sys.argv[1]); src=open(f).read()
    m=re.search(r'\(\*\s*MAIN:([^*]*)\*\)',src)
    if not m: print("VERDICT: FAIL (no '(* MAIN: thm1 thm2 *)' line)"); return 1
    mains=m.group(1).split()
    if not mains or not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_'.]*",x) for x in mains):
        print("VERDICT: FAIL (bad MAIN line)"); return 1
    code=strip_comments(src); bad=False
    for n,line in enumerate(code.split('\n'),1):
        if FORBID.search(line): print(f"forbidden keyword, line {n}: {line.strip()}"); bad=True
    if bad: print("VERDICT: FAIL (no Admitted/admit/Axiom/Parameter/Conjecture or checker switches allowed)"); return 1
    tmp=tempfile.mkdtemp(prefix='coqv.')
    try:
        tail="\nSet Printing Width 110.\n"+"".join(f'Check {x}.\nPrint Assumptions {x}.\n' for x in mains)
        marker="\nGoal True. idtac \"@@@VERIFY_TAIL@@@\". exact I. Qed.\n"
        open(os.path.join(tmp,'Main.v'),'w').write(src+"\n"+marker+tail)
        try: p=subprocess.run(['coqc','-w','none','Main.v'],cwd=tmp,capture_output=True,text=True,timeout=900)
        except subprocess.TimeoutExpired: print("VERDICT: FAIL (coqc timeout 900s)"); return 1
        out=p.stdout+p.stderr
        if p.returncode!=0:
            print(out[-6000:]); print(f"VERDICT: FAIL (coqc exit {p.returncode})"); return 1
        if '@@@VERIFY_TAIL@@@' not in out: print(out[-3000:]); print("VERDICT: FAIL (tail marker missing)"); return 1
        tailout=out.split('@@@VERIFY_TAIL@@@',1)[1]
        print(tailout.strip())
        if 'Section Variables' in tailout: print("VERDICT: FAIL (open section / section variables)"); return 1
        nonwl=[]; inax=False; closed=0; axblocks=0
        for line in tailout.split('\n'):
            if line.startswith('Closed under the global context'): closed+=1; inax=False; continue
            if line.startswith('Axioms:'): axblocks+=1; inax=True; continue
            if inax and line and not line[0].isspace():
                name=line.split(':')[0].strip().split()[0]
                if name in mains: inax=False; continue
                if not WHITELIST.match(name): nonwl.append(name)
        if closed+axblocks!=len(mains): print("VERDICT: FAIL (could not read assumptions for every MAIN theorem)"); return 1
        if nonwl: print("NON-STANDARD ASSUMPTIONS:",sorted(set(nonwl))); print("VERDICT: FAIL (depends on non-standard axioms)"); return 1
        print(f"VERDICT: PASS (compiled; MAIN theorems: {' '.join(mains)}; only standard-library axioms)"); return 0
    finally: shutil.rmtree(tmp,ignore_errors=True)
sys.exit(main())
