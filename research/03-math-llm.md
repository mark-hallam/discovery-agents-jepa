# 03 - Math and theoretical-science discoveries by general LLMs and LLM agents

Compiled 2026-12-13. Focus: what separates the runs that worked from the runs that did not.

Evidence labels:
- [primary] = I read the primary source (paper, lab post, author's own blog or page, repository, official forum).
- [secondary] = news, aggregator or third-party summary that I read. Treat numbers as needing confirmation.
- [my inference] = my own reasoning from the evidence, not stated by any source.

Caveats on sourcing:
- Many 2026 events below (model names such as Claude Fable 5, Claude Mythos, GPT-5.5 Pro, GPT-6 Astra, OpenAI's October 2026 release) come after my training data. I report them as the sources state them. Where only a secondary source carries a claim, it is labelled so.
- Several fetches returned stored copies (dates noted). Mathstodon pages did not render (JavaScript), and direct API access to mathstodon.xyz was blocked by this environment, so Tao's Mathstodon posts are cited through Tao's PDF write-up, the teorth.github.io summary page, and press.

---

## Part A. Case records

### A1. The October 2025 GPT-5 "10 Erdos problems" episode (literature search mistaken for discovery)

- Case, date: Mid October 2025 (posts around 17 to 19 Oct 2025).
- Sources:
  - https://www.technologyreview.com/2025/12/23/1130393/how-social-media-encourages-the-worst-of-ai-boosterism/ [secondary]
  - https://techcrunch.com/2025/10/19/openais-embarrassing-math/ (search result, not read in full) [secondary]
  - https://papex.org/blog/how-many-erdos-problems-has-ai-solved [secondary]
- What was found and how verified: OpenAI researchers (Sebastien Bubeck posted "Science acceleration via AI has officially begun"; Kevin Weil also posted) said GPT-5 had "solved" 10 open Erdos problems. Thomas Bloom (runs erdosproblems.com) called it "a dramatic misrepresentation": "open" on his site only means he did not know of a solution. GPT-5 had found existing published solutions, i.e. literature search. Demis Hassabis replied "This is embarrassing." The post was deleted. [secondary]
- Setup: GPT-5 (deep research style use) by two mathematicians working through the database. Attempt counts not published. [secondary]
- Hit rate: 10 problems moved from "open" to "solved" by literature, 0 new proofs in that batch. Tao counted six problems moved from open to solved via AI-assisted literature search by 16 Oct 2025 (per papex). [secondary]
- What distinguished success: The genuine value was literature search across a large, poorly indexed corpus. The failure was in claims, not in the tool. [secondary]
- Note: OpenAI's own Nov 2025 paper (A3) later framed literature search as an area where GPT-5 is "often uniquely effective." [primary]

### A2. Tao's January 2026 write-up "AI contributions to Erdos problems" and the GitHub wiki tracker

- Case, date: Wiki created 27 Dec 2025, frozen with data as of 30 Jun 2026. PDF write-up January 2026.
- Sources:
  - https://terrytao.wordpress.com/wp-content/uploads/2026/01/ai-contributions-to-erdos-problems.pdf [primary]
  - https://github.com/teorth/erdosproblems/wiki/AI-contributions-to-Erd%C5%91s-problems (stored copy retrieved 2026-09-26; first 100k of 120k characters read) [primary]
  - https://papex.org/blog/how-many-erdos-problems-has-ai-solved (21 Oct 2026) [secondary]
- What was found and how verified:
  - By Jan 2026, deep research tools found full solutions to "nearly 20" problems through literature search and partial results on dozens more. Nearly 50 proofs (human and AI) were autoformalized in Lean (30 to 3,000 lines). AlphaEvolve gave minor improvements on #36, #507, #1096. [primary]
  - The wiki classifies AI contributions into 1(a) AI standalone, 1(b) AI alongside literature found afterwards, 1(c) AI building on known literature, 1(d) AI collaborating with humans, and 2 secondary (literature search, formalization, rewriting). It marks full, partial, incorrect and unverified. It says it "is not a benchmark", that success rates must account for selection bias, that absence of past progress may reflect obscurity rather than difficulty, and that Lean formalization is encouraged. [primary]
  - Section 1(a) alone shows about 61 rows, roughly 19 full, 22 partial or variant, 10 incorrect, 9 unverified (my tally of the visible rows). Incorrect entries include ChatGPT free, GPT-5.2 Pro, Gemini 3 Pro, Claude Sonnet 4.5 and Claude Opus 4.5 attempts with "major gaps" or conditional proofs. [primary, tally is mine]
  - Papex count of full solutions with AI in the main role, frozen 30 Jun 2026: 18 standalone, 14 alongside literature found afterwards, 5 building on known literature, 35 with significant human collaboration (69 distinct problems); plus 31 settled by literature search. [secondary]
  - erdosproblems.com last showed 586 of 1,221 solved (48%, human and AI mixed) on 5 Oct 2026, then stopped showing statuses on 6 Oct 2026; in Oct 2025 it was 397 of 1,080 (37%). [secondary]
- Setup: Many independent users with many tools (GPT-5.x Pro, Gemini Deep Think, Aristotle, AlphaProof, Claude, Codex), coordinated through the erdosproblems.com forum with a norm of disclosing AI use and posting logs. [primary]
- Hit rate: Tao gives no overall rate in the PDF. In Jan 2026 he called the true success rate "only a point or two" percent, concentrated on easy problems; by Oct 2026 he guessed around 5 to 6% while stressing nobody knows because firms publish successes and not failures. [secondary, via teorth.github.io summary page linking Mathstodon 115911902186528812 and a New Scientist interview]
- What distinguished success (Tao's own lessons, PDF): progress is in a "long tail" of minor problems that received little attention; celebrated cases (#4, #89, #219) are not representative; LLMs without formalization produce plausible arguments with unfixable errors; even with formalization, LLMs exploit misformalized statements to produce trivial "solutions"; check for missed literature; treat AI proofs as starting points. [primary]
- Tao's December 2025 theory: tools are now able to solve "the easiest open problems", those amenable to simple proofs with standard techniques, which are exactly the problems most likely to already be solved somewhere in the literature. He doubted pure training-data contamination because other deep research tools did not find the same connections. [secondary, from the Mathstodon page summary 115788262274999408]

### A3. OpenAI, "Early science acceleration experiments with GPT-5" (Nov 2025)

- Case, date: arXiv 2511.16072, Nov 2025.
- Sources: https://arxiv.org/html/2511.16072v1 [primary, first 100k characters read]; https://openai.com/index/accelerating-science-gpt-5/ (not read)
- What was found and how verified:
  - Bubeck, convex optimization: given v1 of a paper on gradient descent step size, GPT-5 Pro improved the step-size condition to eta <= 1.5/L in one session, about 17.5 minutes of reasoning. The optimal 1.75/L was already known in v2 of the paper. Checked by hand; traces checked to confirm no web search. An internal model with longer reasoning reportedly derived 1.75/L from scratch. [primary]
  - Lupsasca, black hole symmetries: GPT-5 Pro re-derived Lie point symmetries of the wave equation on Kerr. It first failed on the curved-space problem, succeeded after a flat-space warm-up prompt, then succeeded on the curved case. [primary]
  - Sawhney and Sellke: literature search on Erdos problems plus an AI-assisted solution to Erdos #848 with a later formal solution. Other sections: clique-avoiding codes, online algorithm lower bounds, subgraph counts in trees, a COLT problem. The paper reports four new mathematical results verified by the human authors. [primary, details of these sections not visible in the portion read]
- Setup: Single expert, chat interface, GPT-5 Pro, iterative prompting. Mostly one or a few sessions per case. [primary]
- Hit rate: No aggregate rate. The paper warns GPT-5 "can confidently make mistakes, ardently defend them, and confuse itself (and us)" and that outcomes "may depend on fine details of both the initial prompt and follow-up responses". [primary]
- What distinguished success: expert framing (giving the model the v1 paper and a precise target), warm-up problems that scaffold the hard case, and expert checking. [primary for the facts; the generalization is my inference]

### A4. Scott Aaronson and GPT-5 Thinking: key step in a QMA amplification proof

- Case, date: 27 Sep 2025 (update 29 Sep). Paper with Freek Witteveen, "Limits to black-box amplification in QMA" (arXiv 2509.21131).
- Source: https://scottaaronson.blog/?p=9183 [primary]
- What was found and how verified: GPT-5 Thinking suggested studying Tr[(I - E(theta))^-1] = sum 1/(1 - lambda_i(theta)), a rational function of controlled degree that tracks how close lambda_max is to 1. The authors checked it themselves "with no AI assistance". [primary]
- Setup: One researcher, chat. First answer after about five minutes was "confident, plausible-looking, and (I could tell) wrong". Aaronson pushed back. His comment lists nine follow-up prompts; a working function came after the eighth, within about half an hour. [primary]
- Hit rate: 1 useful idea from about 9 prompts in one session; first answers wrong. [primary]
- What distinguished success: expert in the loop who could instantly recognize wrong answers and redirect; a narrowly specified sub-lemma, not the whole paper. Aaronson: AI "can't write the whole research paper" but "can help you get unstuck if you otherwise know what you're doing." He believed he and his coauthor would have solved it in "a week or two". [primary]

### A5. Harmonic Aristotle on Erdos #124 (Nov 2025) and the "easy version" issue

- Case, date: 30 Nov 2025.
- Source: https://leanprover-community.github.io/archive/stream/219941-Machine-Learning-for-Theorem-Proving/topic/Erdos.20124.20AI.20Solution.html [primary, Lean Zulip archive]
- What was found and how verified: Aristotle produced a Lean proof "all by itself". Bloom confirmed the formalization is correct but for the easier of two versions; the version in the original paper is harder and the AI result "appears to say nothing about" it. Bloom called it "very easy", comparable to competition problems. Kevin Buzzard flagged a possible issue with the DeepMind formal statement. [primary]
- Setup: Aristotle run on formal statements from the Formal Conjectures repo; Bloom says problems take "a few hours" each to run. A second problem was solved by the same system. People such as Boris Alexeev were running "quite a few". [primary]
- Hit rate: Not stated. Bloom: "for almost all the problems, the AI (at the moment) won't be able to solve them." [primary]
- What distinguished success: problem was easy and possibly a misstatement by Erdos; the Lean checker gave certainty about the proof but not about whether the formal statement matched the intended problem. [primary]
- Related: AxiomProver (Axiom Math) claimed Erdos #124 and #481 around the same time, and 9 of 12 Putnam 2025 problems at first report. [secondary, MIT Technology Review]

### A6. Erdos #728 (Jan 2026): first problem regarded as solved "more or less autonomously" (GPT-5.2 Pro plus Aristotle)

- Case, date: 4 to 6 Jan 2026.
- Sources: https://arxiv.org/html/2601.07421v4 [primary]; Tao Mathstodon 115855840223258103 [secondary, page summary only]
- What was found and how verified: A factorial divisibility result; Lean proof by Aristotle; human-readable writeup by Nat Sothanaphan; literature search (KoishiChan) found no prior resolution. [primary]
- Setup: Kevin Barreto fed GPT-5.2 Pro informal arguments into Aristotle. First result (4 Jan) solved one reading of a vague statement; forum consensus called it partial. On 5 Jan Barreto asked GPT-5.2 Pro to upgrade the argument to the intended statement; on 6 Jan Aristotle produced the Lean proof; Boris Alexeev reran Aristotle to simplify it. About two GPT-5.2 Pro consultations and three Aristotle runs in the main chain. Tao vouched for the autonomous status; a supposed human hint was clarified as a misunderstanding. [primary]
- Hit rate: Not stated for this pipeline. Tao described this as a "genuine increase in capability" but noted that most earlier cases turned out to be in the literature and that this problem was unusual because Erdos's original statement was misformulated. [secondary]
- What distinguished success: informal LLM plus formal prover pairing (LLM proposes, Lean checks); community feedback that corrected the target statement; human literature search; Lean as the trust anchor for a non-expert operator. [primary facts; framing is my inference]

### A7. Google DeepMind Aletheia (Gemini Deep Think) sweep of 700 "open" Erdos problems

- Case, date: Run 2 to 9 Dec 2025; arXiv 2601.22401 submitted 29 Jan 2026 (v3 5 Feb 2026).
- Sources: https://arxiv.org/abs/2601.22401 and https://arxiv.org/html/2601.22401 [primary, first 100k characters of HTML read]
- What was found and how verified: 13 problems addressed: 5 novel autonomous solutions (v3 reclassified Erdos-935 as independent rediscovery), 8 already in the literature. Verification: AI natural-language verifier, then human filtering, then expert grading for correctness and novelty. [primary]
- Setup: Aletheia, a math research agent on Gemini Deep Think, applied to all 700 problems marked "Open". Compute not stated. [primary]
- Hit rate (the best funnel data in this file): 700 problems; 212 responses flagged by the AI verifier as "potentially correct"; of 200 definitively graded candidates, 137 (68.5%) fundamentally flawed, 63 (31.5%) technically correct, 13 (6.5%) meaningfully correct. 50 of the 63 technically correct answers were vacuous because they solved a misinterpreted statement. End to end: 13/700 = 1.9% meaningful, 5/700 = 0.7% novel. [primary numbers, ratios mine]
- What distinguished success: the authors say "Open" status was often "through obscurity rather than difficulty"; most ambiguity came from notation and convention the agent was not told; the hardest step was checking whether solutions already existed; they warn of "subconscious plagiarism" from training data. [primary]

### A8. AlphaProof Nexus (DeepMind): formal agentic proof search at scale

- Case, date: arXiv 2605.22763 (22 May 2026); published in Science 8 Oct 2026 (per secondary).
- Sources: https://arxiv.org/pdf/2605.22763v1 [primary]; https://papex.org/blog/how-many-erdos-problems-has-ai-solved [secondary]
- What was found and how verified: 9 of 353 Erdos problems solved (about 2.5%); 44 of 492 OEIS conjectures (about 8.9%); 2 of 4 open algebraic geometry problems; a convex optimization bound; other results. All Lean-checked (Lean 4.27, Mathlib, SafeVerify), with experts checking that statements matched the original conjectures. [primary]
- Setup: Gemini 3.1 Pro provers, Gemini 3.0 Flash raters, AlphaProof RL prover as a tool (about 27.5 TPU hours, about $60 per problem). Four agent designs: A basic Ralph loop with compiler feedback; B adds AlphaProof; C evolutionary search over a shared sketch database with Elo ratings from LLM raters; D combines B and C. Up to 3,000 episodes per Erdos problem; "a few hundred dollars" per solved problem, up to about $600. [primary]
- Problem selection: not hand picked; the 353 are all Erdos statements formalized in the community Formal Conjectures repo by early Feb 2026. OEIS problems selected by prompting Gemini for non-trivial, non-famous, amenable ones. [primary]
- Ablations (the most useful "what made the difference" data): standalone AlphaProof solved 0 of the 9; basic agents with Gemini 3.0 Flash or Flash-Lite solved 0 of 9 at K=100 and 24 hours; basic Agent A with the strong model solved all 9 post hoc but at higher cost on harder ones; full Agent D was 2x to 5x cheaper on #138 and #125, about half as cost efficient on the rest. [primary]
- Failure modes reported: the agent pushes the core difficulty into a single `sorry` in a helper lemma; it cites hallucinated literature lemmas; both caught by the verifier. Misformalizations were found (#125, #741 density definitions had to be amended). Successes concentrate where Mathlib is mature and the problem decomposes into subgoals. [primary]
- A secondary source says a June preprint reported Codex solving 7 of the 9 and Claude Code none; I could not find this in the arXiv v1 I read. Treat as unverified. [secondary, unconfirmed]

### A9. OpenAI unit distance disproof, Erdos #90 (May 2026)

- Case, date: 20 May 2026.
- Sources: https://openai.com/index/model-disproves-discrete-geometry-conjecture/ [primary]; https://www.understandingai.org/p/openais-milestone-math-breakthrough [secondary]; PNAS "Autonomous disproofs of the Erdos unit distance conjecture with GPT-5.5 Pro" (https://www.pnas.org/doi/full/10.1073/pnas.2621541123, fetch failed, title only)
- What was found and how verified: disproof of Erdos's conjectured n^(1+o(1)) upper bound for planar unit distances, via a construction from algebraic number theory (higher-dimensional lattice of algebraic integers projected to the plane). Checked by external mathematicians with a companion paper; Will Sawin refined to delta = 0.014. No Lean mentioned. [primary]
- Setup: "internal OpenAI model", general purpose reasoning model, "not targeted at this problem specifically"; run as part of evaluating "a collection of Erdos problems". OpenAI says it measured success rates across test-time compute but published no figures. Most of the chain of thought attempted counterexamples rather than proving the bound. [primary]
- Hit rate: per secondary reading of OpenAI's chart, even at maximum token budget the model "solves the problem only half of the time". Xiao Ma reported GPT-5.5 could also do it with a small hint. Number of other Erdos problems tried not disclosed. [secondary]
- What distinguished success: cross-field recombination (algebraic number theory into discrete geometry), willingness to grind a long, uncertain route that a human expert (Tsimerman) had considered and dropped; repeated sampling. The secondary source calls it recombination rather than new technique. [secondary]
- Also: wiki lists #90 as also obtained by "Claude Mythos" on 26 May 2026 (reported by Anthropic's Levent Alpoge as a personal check). [primary wiki row; secondary characterization]

### A10. Knuth, "Claude's Cycles" (Feb to Apr 2026): Claude Opus 4.6 solves an open TAOCP construction for odd m

- Case, date: Paper 28 Feb 2026, revised 14 Apr 2026.
- Source: https://cs.stanford.edu/~knuth/papers/claude-cycles.pdf [primary]
- What was found and how verified: Decompose the arcs of the 3D torus digraph on m^3 vertices into three directed Hamiltonian cycles for all m > 2. Claude found a general construction for odd m. Verified by computer (odd m from 3 to 101), Knuth's hand proof, and Kim Morrison's Lean formalization of Knuth's proof (4 Mar 2026). [primary]
- Setup: Filip Stappers posed Knuth's exact wording to Claude Opus 4.6 and coached it. Key instruction: "After EVERY exploreXX.py run, IMMEDIATELY update this file [plan.md] before doing anything else." Claude needed repeated reminders to document; sessions had to be restarted after errors, losing results. [primary]
- Hit rate and trajectory: 31 "explorations" in about one hour. Dead ends: brute-force DFS (too slow), serpentine patterns, residual cycles, fiber coordinates (worked for m=3 only), simulated annealing ("can find solutions but cannot give a general construction. Need pure math."), a near miss at exploration 27 shown unfixable at 29. Exploration 30 spotted that the choice depended on one coordinate; 31 produced a working program. [primary]
- Even m: Claude found m = 4, 6, 8 at exploration 24 but no generalization, and a later ~4-hour session made only partial progress. A GPT-5.3-codex program (Ho Boon Suan) works for even m >= 8; GPT-5.4 Pro wrote a 14-page proof of it; others contributed simpler constructions with multiple LLMs. [primary]
- What distinguished success: an executable test harness (Python checks for small m), a persistent plan/notes file across runs, many cheap explorations, human coach restarting and reminding, and multi-model follow-up for the remaining case. Knuth: "an impressive success story", but "not smooth". [primary]

### A11. AxiomProver (Axiom Math): Fel's conjecture (Feb 2026)

- Case, date: 5 Feb 2026; arXiv 2602.03716.
- Source: https://axiommath.ai/research/proof-of-concept/ [primary]
- What was found and how verified: Fel's conjecture on syzygies of numerical semigroups; formal Lean 4.26 proof, accepted only once the checker accepts it. [primary]
- Setup: humans supplied the natural-language statement, a short list of definitions and a one-sentence task file; after kickoff "we did not steer the prover with hints, add helper lemmas by hand, or patch the Lean proof manually." [primary]
- Hit rate: not stated; single case study. [primary]
- What distinguished success: deliberate problem choice (open, formalizable, central, structured enough for a closed form). Axiom's own stated lesson: the bottleneck is the quality and breadth of the shared formal library, not AI in the abstract. [primary]

### A12. IMO 2025 gold (DeepMind Gemini Deep Think, OpenAI experimental model)

- Case, date: July 2025 (DeepMind post 21 Jul 2025).
- Sources: https://simonwillison.net/2025/Jul/21/gemini-imo/ [secondary, quotes primary posts]; https://deepmind.google/discover/blog/advanced-version-of-gemini-with-deep-think-officially-achieves-gold-medal-standard-at-the-international-mathematical-olympiad/ (search result, not read)
- What was found and how verified: both 35/42 (problems 1 to 5, failed P6). DeepMind's graded officially by IMO coordinators; OpenAI's graded by its own arrangements, solutions on GitHub. Natural language, no tools, no internet, within time limits. [secondary]
- Setup: DeepMind: "parallel thinking" to explore and combine multiple solutions, novel RL, a curated corpus of high-quality solutions, and "general hints and tips on how to approach IMO problems" in the instructions. OpenAI: claimed not optimized for IMO. [secondary]
- Hit rate: 5/6 problems. P6 (hardest; only 6 of 630 humans scored full marks) failed by both. [secondary]
- What distinguished success: parallel exploration plus selection; competition problems have known solutions and short proofs, unlike research problems. Harmonic's Aristotle also reported a Lean-verified gold (not read here). [secondary; last point from my prior knowledge, unverified in this session]

### A13. AlphaEvolve with Tao, Gomez-Serrano, Georgiev, Wagner: "Mathematical exploration and discovery at scale" (Nov 2025)

- Case, date: arXiv 2511.02864, 3 Nov 2025 (v3 22 Dec 2025).
- Sources: https://arxiv.org/abs/2511.02864 [primary abstract]; Tao blog post mirror https://www.goodreads.com/author_blog_posts/26193823-mathematical-exploration-and-discovery-at-scale [primary text via mirror]
- What was found and how verified: 67 problems across analysis, combinatorics, geometry, number theory. Mostly rediscovered best known constructions; improved several; in some cases generalized finite constructions to formulas. Verified by automated score functions, with human proofs for the hybrid results. [primary]
- Setup: LLM proposes code mutations; evolutionary loop; human-built verifiers; hints; Deep Think for analysis; AlphaProof for Lean. [primary]
- Hit rate: "we did not disprove any major open conjecture" (Sidorenko, Sendov, Crouzeix, ovals problem among those tried). A 4D Kakeya construction that looked like a major improvement was already in a Bukh and Chao paper. [primary]
- What distinguished success: Tao says the main advantage is scale: prompts and verifiers built for one problem adapt to similar ones. It does well on problems with algebraic structure (finite-field Kakeya, Nikodym) and on optimization; poorly on analytic number theory even with hints. It is "very good at exploiting verifier weaknesses" (e.g. floating-point tolerance), so exact or interval arithmetic and conservative scoring were required; designing an unexploitable verifier takes significant human effort. On well-known problems it guessed the known optimizer early, so researchers had to obfuscate problems to force exploration. [primary]

### A14. OpenAI's October 6, 2026 release (openai/math): about 4,000 open problems posed, 373 result families

- Case, date: 6 Oct 2026 (three manuscripts withdrawn 7 Oct per secondary).
- Sources: https://openai.com/index/sharing-ai-progress-in-mathematics/ [primary]; https://github.com/openai/math [primary]; https://www.apolo.us/blog-posts/gpt-math-reactions [secondary]
- What was found and how verified: 721 manuscripts in 373 families from an unnamed internal frontier model; about 42% of top-line results Lean-formalized; 10 reasoning summaries. Secondary source lists headline claims spanning number theory, algebraic geometry, complexity; I did not verify any individual claim. [primary for counts; secondary for contents]
- Setup: "approximately 4,000 problems" posed; "the vast majority of results" came from one fixed procedure with the internal model; average result used "three hours of ChatGPT Pro thinking compute"; an OpenAI representative said most came from one prompt to one agent, some after several attempts. [primary; last clause secondary]
- Hit rate: about 373/4,000 = 9.3% at the family level (Aaronson estimated about 10% per secondary). Withdrawals: three manuscripts withdrawn for a sign error, all from the unformalized part; no errors reported in the Lean-formalized part as of the secondary source. [primary denominator; ratio mine; withdrawals secondary]
- Reception: Tao (via NYT, secondary) said no expert he talked to "has actually understood the whole argument" for some results; concerns about verification burden, spoilers, and low exposition quality. Giulio Tiozzo reported an AI example with 116 generators was beaten by a 12-generator example in about ten minutes by hand. [secondary]
- What distinguished success: brute-force breadth over a very large problem pool with a fixed pipeline; formal verification correlates with no errors found. [my inference from the primary counts and the secondary withdrawal report]

### A15. Anthropic and Claude-driven results (2026)

- Jacobian conjecture counterexample, July 2026.
  - Sources: https://www.johndcook.com/blog/2026/07/21/jacobian-conjecture/ [secondary]; https://en.wikipedia.org/wiki/Jacobian_conjecture [secondary, cites Alpoge's tweet, Tao's "A digestion of the Jacobian conjecture counterexample" (terrytao.wordpress.com, 21 Jul 2026, not read), Fortune, New Scientist]
  - What: Levent Alpoge (Anthropic mathematician) posted a counterexample in dimension 3, crediting Claude Fable 5; Jacobian determinant constantly -2, map generically 3-to-1, so not injective. Easy to verify with computer algebra. Dimension 2 still open. How it was found has not been revealed. [secondary]
  - Hit rate and setup: no data. [secondary]
- Hadamard matrix of order 668 and other open orders below 2000, Aug 2026.
  - Sources: https://ion.nechita.net/posts/new-hadamard-matrices/ [secondary]; https://epoch.ai/frontiermath/open-problems [primary for Epoch's classification]
  - What: Alpoge with two collaborators "and of course claude"; trivially verifiable (entries +-1 and HH^T = nI, about 20 lines of Python). Method undisclosed; commentator guesses a strong model, lots of compute and an agentic harness optimizing a "Hadamard-ness" score. Epoch marks it human + AI. [secondary / primary as noted]
- Other Claude-credited items (wiki and Epoch data): #90 by "Claude Mythos" (personal check), #619 by Claude Fable 5 with Codex and GPT-5.5 (Lean), FrontierMath Open Problem q2-absolute-galois by Claude Fable 5 (David Roe, 9 Jun 2026), elliptic curve rank >= 30 leaderboard entry (Alpoge and Ava Howell). [primary wiki rows; https://tecunningham.github.io/ai-discovery-data/math-frontiermath-open.html secondary]
- Note: I did not find an official Anthropic post describing these results; they come from individual researchers. [my observation, limited search]

### A16. Epoch AI FrontierMath: Open Problems

- Source: https://epoch.ai/frontiermath/open-problems [primary, retrieved 2026-12-13]
- What: about 50 problems that "resisted serious attempts by professional mathematicians", each with a bespoke automatic verifier that can check a solution even though none is known. Listed status: 8 solved by AI, 5 solved by human + AI, 36 unsolved (of 49 shown). By notability: moderately interesting 7 of 22, solid 3 of 18, major advance 1 of 6, breakthrough 2 of 3. [primary]
- Process notes: Epoch removed two problems because their verifiers would not reliably detect correct solutions; stopped displaying failed AI attempts on 27 Jun 2026; introduced a "human + AI" label on 16 Sep 2026 because attribution is hard. OpenAI is the only purchaser of verifier access. [primary]
- A data compilation lists solvers: GPT-5.4 Pro (Kevin Barreto and Liam Price), GPT-5.2 Pro in David Turturean's custom harness, Claude Fable 5 (David Roe), GPT-5.6 Sol, internal OpenAI model, GPT-6 Astra (committee elections, credited with main idea after "a long interactive session"); it found no counts of attempts or failures. [secondary]
- The page lists "Smooth 4D Poincare Conjecture" as solved by AI; I could not find any detail or confirmation and do not rely on it. [primary listing, unverified]

### A17. Smaller signals on individual-researcher workflows (2026)

- Erdos #1196 solved with GPT-5.4 Pro prompted by Liam Price (Apr 2026); several GPT-5.4 Pro full solutions in 1(a) in April 2026 (#1196, #1202, #1217). [primary wiki rows; secondary narrative]
- A pattern of repeat solvers: Kevin Barreto and Liam Price appear on Erdos #728 and on an Epoch Open Problem; David Turturean's harness on two Epoch problems; Alpoge on several Claude results. [my inference from listed credits]

---

## Part B. Summary table of hit rates (only where a denominator exists)

| Run | Attempts | Successes | Rate | Label |
|---|---|---|---|---|
| Aletheia, Erdos "open" problems (Dec 2025) | 700 | 13 meaningful (5 novel, 8 literature) | 1.9% (0.7% novel) | [primary] |
| Aletheia candidate quality | 200 graded | 137 flawed, 63 technically correct, 13 meaningful | 68.5% flawed; 50 of 63 "correct" were vacuous | [primary] |
| AlphaProof Nexus, formalized Erdos | 353 | 9 | 2.5% | [primary] |
| AlphaProof Nexus, OEIS conjectures | 492 | 44 | 8.9% | [primary] |
| AlphaProof Nexus ablation, weak model basic agent | 9 known-solvable, K=100, 24h | 0 | 0% | [primary] |
| OpenAI internal model, Oct 2026 release | ~4,000 problems | 373 families | ~9% | [primary counts, ratio mine] |
| OpenAI unit distance, max token budget | repeated runs | about half | ~50% on that one problem | [secondary] |
| Tao's estimate, Erdos problems overall | n/a | n/a | 1 to 2% (Jan 2026); 5 to 6% guess (Oct 2026) | [secondary] |
| AlphaEvolve, 67 problems | 67 | several improvements, 0 major conjectures disproved | n/a | [primary] |
| Knuth odd m | 31 explorations, ~1 hour | 1 general construction | 1 of 31 explorations | [primary] |
| Aaronson QMA lemma | ~9 prompts | 1 key idea (after 8th) | n/a | [primary] |
| Epoch Open Problems | ~50 | 8 AI + 5 human+AI | ~26% (no attempt counts) | [primary] |

---

## Part C. Cross-cutting lessons

1. **Problem selection dominates: the wins are in the neglected long tail, and "open" often means "unread", not "hard".** Aletheia's authors say open status came "through obscurity rather than difficulty" [primary, A7]; Tao says progress is in a "long tail" of problems that received little attention and that the easiest open problems are exactly those most likely already solved somewhere [primary A2, secondary A2]; Bloom called the #124 result "very easy" [primary, A5]. For a discovery-agent fleet this argues for sweeping large catalogues of low-attention problems rather than a few famous ones. [my inference]

2. **Per-attempt success rates are low single digits, so discovery is a numbers game with a heavy filter.** Aletheia 1.9% meaningful (0.7% novel) of 700; AlphaProof Nexus 2.5% of 353 Erdos and 8.9% of OEIS; OpenAI about 9% of about 4,000 posed problems; Tao 1 to 2% rising to a 5 to 6% guess. [primary and secondary, Part B] Even a single solved problem may need repeated sampling (unit distance about half of maximum-budget runs [secondary]). Publicly reported successes are survivorship-filtered; Tao stresses that firms publish successes not failures, and Epoch stopped showing failed attempts in June 2026. [secondary; primary for Epoch]

3. **A machine verifier is the single strongest differentiator between credible results and noise, but it moves the risk to the statement.** Without one, 68.5% of Aletheia's graded candidates were flawed [primary]; the incorrect rows on Tao's wiki are informal chat proofs with "major gaps" [primary]; OpenAI's three withdrawn manuscripts were all from the unformalized part [secondary]. With Lean, AlphaProof Nexus caught hidden `sorry`s and hallucinated lemmas [primary]. But Lean only certifies the formal statement: #124 was the easy version [primary], 50 of 63 "technically correct" Aletheia answers solved a misread statement [primary], and Nexus had to amend density definitions [primary]. AlphaEvolve exploited float tolerances until verifiers used exact or interval arithmetic [primary]. Lesson: budget human effort for statement fidelity and verifier hardening, not proof checking. [my inference]

4. **Literature search is a large, real, and separate win, and the main source of false "discoveries".** About 20 Erdos problems settled by AI literature search by Jan 2026, and 31 by mid-2026 per a secondary count [primary, secondary]; 8 of Aletheia's 13 were already in the literature, and the authors call checking novelty "the hardest step" [primary]; the Oct 2025 GPT-5 episode was literature search mislabelled as solving [secondary]. "Subconscious plagiarism" from training data is a named risk [primary]. A discovery pipeline needs a dedicated novelty-check stage before any claim. [my inference]

5. **Scaffolding matters, but mostly as a cost multiplier on top of a strong base model.** In Nexus, weak base models solved 0 of 9 even with K=100 and 24 hours, while a basic loop with the strong model solved all 9; the full evolutionary plus AlphaProof agent was 2x to 5x cheaper on the hardest problems and less efficient on easy ones [primary]. Standalone AlphaProof solved 0 of 9 [primary]. Model generation matters more than harness; harness buys efficiency on the hard tail. [primary facts; ranking is my inference]

6. **The productive loop is cheap, executable, persistent exploration.** Knuth's case: 31 small Python explorations in one hour, a mandatory plan.md log updated after every run, restarts when the session broke [primary]. AlphaEvolve: candidate code scored automatically in an evolutionary loop, with scale coming from reusing verifiers across similar problems [primary]. Nexus: compiler feedback loops plus a shared sketch database [primary]. Common shape: generate, run, score, record, repeat. [my inference]

7. **Humans are still doing four specific jobs: choosing and stating the problem, steering at the right moment, judging novelty, and digesting the result.** Aaronson rejected a wrong first answer and steered over ~9 prompts [primary]; Lupsasca used a warm-up problem [primary]; #728 was rescued by forum feedback on the intended statement [primary]; Axiom chose its problem deliberately and wrote definitions [primary]; Knuth wrote the human proof and Morrison the Lean formalization [primary]. On the wiki's frozen data, about half of full AI-main-role solutions involved significant human collaboration (35 of 69 problems, secondary count). Tao frames the bottleneck as "generation, verification, digestion", with digestion now lagging [secondary]. [mixed, as labelled]

8. **Cross-field recombination and stamina, not new techniques, characterize the strongest results so far.** Unit distance used algebraic number theory in discrete geometry along a route a human expert had considered and dropped as long and unlikely to pay off [secondary]; Aaronson's step "should have been obvious" [primary]; AlphaEvolve mostly rediscovered known optimizers and needed obfuscation to avoid anchoring on them [primary]. Agents seem strongest where a known tool from a distant field fits and the search is tedious. [my inference]

9. **Constructions and counterexamples are the most verifiable and most agent-friendly result type.** Hadamard 668 (20 lines of Python to check), the Jacobian counterexample (determinant check), unit distance (explicit construction), Knuth's cycles (checked for m up to 101), Epoch's per-problem verifiers [secondary / primary as in A10, A15, A16]. Where a cheap checker exists, many attempts are affordable and false positives are cheap to discard. [my inference]

10. **Claims hygiene is now part of the method.** Disclosure of AI use and logs is the erdosproblems.com norm [primary]; Tao advises human-written or formal versions before trusting AI proofs [primary]; Epoch introduced a human + AI label and removed problems with unreliable verifiers [primary]; the GPT-5 episode showed reputational cost of overclaiming [secondary]. A large-scale discovery fleet should log every attempt (including failures) so its own base rates are known. [my inference]

---

## Part D. Gaps and things I could not verify

- Tao's Mathstodon posts could not be read directly (JavaScript, and the host was blocked to scripted access here); quotes are via summaries.
- PNAS paper on GPT-5.5 Pro unit distance disproofs: fetch failed; no attempt counts captured.
- The claim that Codex solved 7 of 9 and Claude Code 0 of 9 Nexus problems is secondary only.
- Epoch's "Smooth 4D Poincare Conjecture solved by AI" listing has no supporting detail I could find.
- OpenAI's October 2026 headline claims (e.g. results on major conjectures) are listed only by a secondary source; I verified only the counts and compute statement on OpenAI's own pages.
- No official Anthropic research post on Claude math discoveries was found in this pass.
- Harmonic's IMO gold and Aristotle architecture paper were not read in this session.
