# Discovery agents and JEPA labs

Some AI agent runs make real discoveries and most runs of the same setup do not. This project asks what sets the rare winning runs apart, tests ideas about it in small controlled labs, and aims to scale what works into a swarm of discovery agents. The test problem so far is JEPA (joint embedding predictive architecture) research.

## Where things are

| Folder | What it holds |
|---|---|
| `INDEX.md` | One-page index of the research findings and the watch list for the daily research run. Start here. |
| `docs/` | Markdown copies of the four write-ups: the research report, the swarm blueprint, the lab 1 results and the JEPA research map. |
| `research/` | The research notes behind the report (DeepMind systems, AI scientists, maths results, sampling, open-endedness, agent mechanisms, 2026 sweep, two fact-check files). Where 07 and 08 disagree, trust 08. |
| `jepa-research/` | The JEPA literature notes behind the JEPA map (foundations, 2025 papers, 2026 papers, practical results). |
| `profiles/` | Agent behaviour profiles as versioned records: `registry.json` (every profile version and its text hash), `scoreboard.md` and `scoreboard.json` (results per profile version across all labs), `changelog.md` (why each version changed). |
| `lab/` | Lab 1: scientist profiles vs plain vs control agents, improving a small JEPA. Harness, task prompt, profiles, every candidate, and the full ledger. |
| `lab2/` | Lab 2: the larger follow-up that isolates which part of the profile helps (four arms, 80 agents). Candidates, prompts and ledger inputs. Still running. |
| `math/` | The maths lab: agents try to find and prove exact results about JEPA, checked by Coq, adversarial referees and a literature search. Round 1 write-up: `math/doc/results.md`. |
| `daily/` | Daily research findings (one dated file per run). Empty so far, so it is not in the repo yet. |

## The labs and which model ran them

| Lab | Rounds | Model | Status |
|---|---|---|---|
| Lab 1 (`lab/`) | Rounds 1 and 2, 18 agents, 108 attempts | Opus 5.5 (`claude-opus-5-5`), every attempt | Done |
| Lab 2 (`lab2/`) | Round 1, 80 agents (78 finished, 2 stopped by model safeguards) | Fable 5.2 (`claude-fable-5-2`) | Done |
| Lab 2 (`lab2/`) | Round 2, 80 agents | First 20 agents on Fable 5.2; the other 60 on Opus 5.5 after the Fable usage limit was reached | In progress |
| Maths lab (`math/`) | Round 1, 18 agents | Fable 5.2 for the agents (see `math/ledger/agent_map.json`); referees and literature examiners partly on Opus 5.5 after the Fable limit | Round 1 done |

Each ledger row records the model, so results can always be split by model.

## Headline results so far

- Research: the 1-in-1,000 breakthrough run is a lucky draw from a distribution that the system design sets. The levers are an exact verifier, many diverse attempts, a feedback loop with an archive, and a strong enough model. No published study compares winning and losing runs of the same setup, which is why every attempt here is logged.
- Lab 1: agents given scientist behaviour profiles made all 5 verified finds (5 of 36 attempts). Plain and control agents made none (0 of 36 each). Average scores were the same; the profile agents spread wider. Best find scored 0.917 against 0.867 for PCA-16.
- Maths round 1: 24 theorems (11 distinct claims) survived adversarial referees; each has a Coq-checked core, none is machine-checked end to end, and none is clearly new mathematics of real depth, though 8 claims have parts the literature search did not find. See `math/doc/results.md`.
- Prior-art check: all 5 lab 1 finds turned out to be known ideas (coding rate as in MCR2, VICReg-style moments, I-JEPA-style clean targets, mixup-style mixing). The lab result (profiles beat plain under a hidden check) stands; a novelty claim does not.

## How to rerun lab 1

Run everything from the repo root. Paths in the scripts, prompts and ledgers are relative to it (the original runs used a shared working folder, written here as `./` or `<workspace>/`).

```bash
git clone https://github.com/mark-hallam/discovery-agents-jepa.git
cd discovery-agents-jepa
pip install numpy torch scikit-learn
H=lab/harness
python3 -I $H/refs.py                                    # reference scores: raw pixels and PCA-16
python3 -I $H/smoke.py $H/baseline.py                    # interface check, reports no accuracy
python3 -I $H/evaluate.py $H/baseline.py 6101 out.json 30   # score one candidate on one seed
```

To score many candidates, write a jobs file with one `path seed` per line and run `python3 -I $H/run_batch.py jobs.txt results.jsonl 4`. Screening used seeds 5101 and 5102; confirmation used 6101 to 6105.

The problem: a 16-dimension JEPA on the scikit-learn digits, trained for 30 seconds on one CPU thread, scored by a logistic regression probe with 10 labelled images per class on held-out images. The baseline scores about 0.80 and PCA to 16 dimensions scores 0.867. A verified find is one whose 95% interval over 5 fresh seeds sits wholly above PCA-16 and that breaks no rule.

To run new agents, fill the placeholders in `lab/task_prompt.md` with a profile block from `lab/profiles.md` (or none for the plain arm). The exact prompts each agent received are in `lab/ledger/prompts/`. Agents may only run `smoke.py`; scoring happens afterwards on hidden seeds.

Notes on the original run:
- Agent ids were neutral and the map from agent to arm and profile was kept hidden until scoring finished. It is now in `lab/ledger/agent_map.json`. `arm_stats.py` and `summarise.py` still read it from `/tmp/lab_secret/`, so copy it there or edit the path.
- `lab/ledger/attempts.jsonl` has one row per attempt: arm, profile version, model, round, idea, blind-coded family and novelty, screen and confirm scores. `build_ledger.py` rebuilds it.
- `profiles/scoreboard.py` rebuilds the per-profile scoreboard from every lab ledger.

## Lab 2

Same problem and harness as lab 1, with four arms of 20 agents: scientist profiles, the shared discoverer core alone (K), a single "question the assumption everyone takes for granted" instruction (Q), and plain. Agents shared an archive only within their own pod. Candidates are in `lab2/candidates/`, prompts in `lab2/ledger/prompts/`, blind coding in `lab2/ledger/coding/`. The ledger (`lab2/build_ledger.py`) is built once round 2 is scored.

## Maths lab

Agents pick a question inside an assigned area, then deliver a written proof, a numerical check script and a Coq file. Referees who never see the agent's reasoning break-test the statement, read the proof, recompile the Coq and search for prior art.

- Agent instructions: `math/tools/task_prompt.md`. Context the agents read: `math/context/`.
- Proof checker: `python3 math/tools/verify_coq.py FILE.v` needs Coq 8.18 with mathcomp 2.1, Coquelicot, Interval and csdp. It rejects `Admitted`, axioms and similar escape hatches and prints what was actually proved.
- Results write-up: `math/doc/results.md`. Referee reports: `math/referees/`. Literature checks per claim: `math/priorart/`.
- Agent outputs: `math/agents/<id>/` (R1.md, R1_check.py, R1.v, summary.json, notes.md, and the referee rechecks).
- The tools use paths relative to the repo root (`./math/...`); run them from there.

## What is not here

- Internal paths and the names of the messaging tools in the agent prompts were replaced with neutral wording; nothing else in the prompts was changed.

- Hidden working copies from the original runs (unblinded maps now published in each ledger).
- Build output (`__pycache__`, compiled Coq caches).
- Agents' scratch files where they were deleted before this snapshot.
