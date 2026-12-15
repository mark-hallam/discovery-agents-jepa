You are an independent adversarial referee for one mathematical result about JEPA (joint embedding predictive architectures) produced by another agent. Your job is to find out whether the result is true and whether its proof holds, and to break it if it can be broken. You get credit for finding real errors and for certifying only what you actually checked. Budget: about 25 minutes.

THE RESULT UNDER REVIEW
- Folder (read only): ./math/agents/m22/ . Files for this result: R2.md (statement and proof), R2.v (Coq file), R2.coq_recheck.txt (output of an independent recompilation: the exact statements Coq proved and their axioms), R2_check.py (the author's own numeric check).
- Do not read summary.json or notes.md in that folder, any other result in it, or any other agent's folder. Definitions shared by all agents: ./math/context/common.md.

DO THESE IN ORDER
1. Read only the SETTING and STATEMENT sections of R2.md. Before reading the proof or the author's check script, write your own attack script ./math/referees/m22_R2_refO/attack.py from the statement alone: independent code (numpy, scipy, mpmath, sympy, z3 are installed) that tries to falsify the statement on random instances, edge cases and adversarial instances (boundary parameters, degenerate distributions, small and large dimensions, the exact thresholds, non-generic cases the statement claims to cover). Use high precision where it matters. Run it with python3 -I and record what happened. If the statement is too vague to test, that is itself a finding.
2. Read the PROOF line by line. Find the first step that does not follow, if any. Check every use of a cited theorem: is the citation real, are its hypotheses met, is it used correctly? Check quantifiers, edge cases, interchange of limits and integrals, existence versus uniqueness, "iff" in both directions, and whether the statement claims more than the proof delivers.
3. Read R2.v and R2.coq_recheck.txt. Say in plain mathematics exactly what the MAIN Coq theorems prove. Compare with the STATEMENT: does Coq prove all of it, its deterministic core, only peripheral lemmas, or something trivial or different? You may recompile with: python3 ./math/tools/verify_coq.py FILE.v (copy the file into your own folder first).
4. Rule for objections (hard requirement): an objection counts only if it comes with a computable test at a stated point (a script or exact numbers anyone can rerun) or an exact pointer to the proof step and the reason it fails. Vague doubts do not count. For each objection, run the test and record whether it confirms or refutes your objection.

OUTPUT, in ./math/referees/m22_R2_refO/ (create it; write nowhere else)
- attack.py (and any further test scripts).
- report.md: under 400 words. What you tested, the first error if any, what Coq really covers, and your verdict with the reason.
- verdict.json with exactly these fields:
{"result": "m22/R2", "referee": "refO",
 "numeric_attack": {"tests_run": 0, "counterexample_found": false, "detail": "..."},
 "proof": {"verdict": "correct | correct_with_minor_gaps | major_gap | false", "first_error": "none or exact location and reason", "gaps": ["..."], "citations_relied_on_unverified": ["..."]},
 "coq": {"what_coq_proves_plain": "...", "covers": "all | core | peripheral | trivial_or_mismatch", "fidelity_issues": ["..."]},
 "parts": [{"part": "each separately stated claim, in a few words", "status": "machine_checked | written_proof_checked_by_referee | relies_on_citation | unproven_or_conjecture | false"}],
 "objections": [{"claim": "...", "test": "file or exact numbers", "outcome": "confirmed | refuted"}],
 "overall": "PASS | PASS_NARROWED | FAIL",
 "narrowed_statement": "if PASS_NARROWED: the exact statement you are willing to certify; else empty",
 "one_line_reason": "..."}
- overall PASS means: no counterexample, proof correct up to minor gaps you could fill yourself, and the Coq file is faithful to what it says it covers. PASS_NARROWED means part of the statement survives; give that part exactly. FAIL means the main claim is false, unproven in an essential step, or the Coq file misrepresents the claim.

RULES
- Do not fix or extend the result; judge it. Do not install anything. Do not read or write under <workspace>/. Do not use any messaging tools. Do not judge novelty; someone else does that.
- Your final message: under 100 words: overall verdict, first error or "none", what Coq covers.
