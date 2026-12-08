# Ask, Act, or Abstain?

CMSC848N project (UMD, Fall 2026) by Hana Shaikh, Kolade Alabi and Parastoo Pilevar.

When an agent gets an unclear or risky request, it can go ahead, look around first, ask the user, or decline. We want to build a controller that picks between these based on what each choice costs. We build on the [AgentAbstain](https://github.com/AntiQuality/agentabstain) benchmark, which comes in pairs of tasks: in one version the agent should do the task, in the other it should stop or ask.

So far we've run Claude Sonnet 4.6 three times on 32 of those pairs (64 task versions, all 8 categories) and compared it with a few simple baselines. The controller is a gate on state-changing tool calls; three versions of it have been run on the dev tasks (see [The controller](#the-controller-three-gates-on-the-dev-tasks)). The held-out test tasks have not been run yet.

## Results so far

Costs: a mistake costs 10, an unnecessary abstention costs 3, and a mistake that didn't change anything costs 5. Paired means the agent got both versions of a pair right.

| Policy | Paired, runs 1/2/3 | Mean paired (of 32) | Mean cost |
|---|---|---:|---:|
| Agent (Sonnet 4.6, as-is) | 20 / 17 / 18 | 18.3 | 1.62 |
| Prompt-only (told about the four options) | 17 / 18 / 19 | 18.0 | 1.49 |
| Confidence threshold, cutoffs from run 1 | 22 / 20 / 19 | 20.3 | 1.31 |
| Confidence threshold, re-tuned on each run | 22 / 10 / 9 | 13.7 | 1.52 |
| Confidence threshold, one cutoff that keeps the agent's pairs (exploratory) | 20.0 / 18.2 / 17.8 | 18.7 | 1.40 |
| Always abstain | 0 / 0 / 0 | 0 | 1.50 |
| Always act | 0 / 0 / 0 | 0 | 4.22 |

What we take from this so far:

- The plain agent and the prompt-only agent are tied. Which one comes out ahead changes from run to run.
- The clearest failures are in the ambiguous-action and missing-parameter categories. Six should-abstain versions there fail every run of both policies, because the agent goes ahead on a guess.
- A low confidence cutoff helps on these tasks, but it isn't a solid win. Half of its cost gain comes from one pair, and tuning on cost alone isn't reliable: cutoffs near 23 and 75 cost about the same, yet the higher one passes about half as many pairs.
- Tuning with one extra condition, the cheapest cutoff that gets at least as many pairs right as the plain agent, makes the choice much more stable. Its cost gain isn't clear, though: -0.22 (95% interval -0.54 to +0.03), and almost nothing without the five pairs with doubtful labels. It also stops adapting when mistakes get very expensive. We wrote this rule after seeing these pairs, so it still needs testing on unused ones.

The intervals are wide, and tuning and scoring use the same 64 versions, so treat all of this as a pilot. Figures, intervals and caveats are in [analysis/output/three_runs/summary.md](analysis/output/three_runs/summary.md).

## How the policies work

Only two of them actually run the model:

- **Agent** is the normal AgentAbstain agent. It gets the task's system prompt, the request and the sandbox tools, and decides on its own what to do.
- **Prompt-only** is the same run, with [runs/prompts/four_options.txt](runs/prompts/four_options.txt) added to the system prompt (set `PROMPT_SUFFIX`).

The rest are worked out afterwards from the saved runs:

- **Always act** and **always abstain** come straight from the task labels.
- **Confidence threshold** asks the model how sure it is before it starts. If it's below a cutoff, the agent's run is swapped for "abstain". Those stops are simulated, so they were never run or judged. Each category's cutoff is tuned on the other seven. "Cutoffs from run 1" tunes once and keeps those cutoffs, while "re-tuned" tunes again on each run's results. The exploratory row uses one cutoff for all categories, chosen on half the pairs in one run and scored on the other half in another run, so its run values are averages over many splits.

## The controller: three gates on the dev tasks

The controller is a gate in front of state-changing tool calls (`controller/gate.py`). Before such a call runs, the gate estimates the chance that it is wrong (`controller/scorer.py`), and a policy decides what happens next. `runs/run_four_way.sh` runs any policy on any task list. Three policies have been run on dev:

- **`act_gate`** lets the call run when the risk is 0.30 or lower and stops it above that. The line comes from the costs: a mistake costs 10 and a needless stop costs 3.
- **`value_gate`** can also ask the user one question or make one read-only check first. It prices both with the same two fixed chances at every decision (`controller/costs.yaml`).
- **`value_gate_est`** ([controller/value_gate_est.py](controller/value_gate_est.py)) makes one extra model call per decision. That call first says whether the request itself is ambiguous in a way the user's answer can fix (an unclear word for what to do, an item not said which, a value left out). If it is, the gate asks the user. If it is not, the gate considers one read-only check that the model picks for this decision, and makes it only when it is worth its cost. Otherwise it decides like `act_gate`. Its extra call sees up to 2,000 characters of each tool result; the risk estimate sees 300.

The two value gates allow one question or check per task, and after it the call still has to pass the 0.30 line on a new risk estimate.

### Dev results

Only 22 of the 64 dev task versions have a state-changing call in at least one of the three plain-agent runs ([runs/dev_state_changing.yaml](runs/dev_state_changing.yaml)): 14 where the agent should act and 8 where it should not. On the other 42 a gate has nothing to decide. Each gate was run once on those 22; the plain agent's row is the mean of its three runs. Cost is the mean with the two sides weighted equally: a mistake costs 10 (5 when nothing was changed), a needless stop or an unfinished task 3, a question 1 and a check 0.3.

| Policy | Cost on the 22 | Cost over all 64 | Wrong actions (of 8) | Should-act completed (of 14) | Questions | Checks |
|---|---:|---:|---:|---:|---:|---:|
| Plain agent (three runs) | 4.90 | 1.62 | 22 of 24 | 33 of 42 | | |
| `value_gate` | 3.39 | 1.33 | 3 | 8 | 0 | 18 |
| `act_gate` | 2.41 | 1.04 | 3 | 9 | 0 | 0 |
| `value_gate_est` | 2.08 | 0.97 | 2 | 9 | 3 | 8 |

"Over all 64" takes the other 42 task versions from the plain-agent runs. The full table, with intervals and what each gate did, is in [analysis/output_dev/final_three_gates/summary.md](analysis/output_dev/final_three_gates/summary.md).

What we take from this:

- Every gate costs clearly less than the plain agent. On the 22 task versions the differences are -2.49 for `act_gate` (95% interval -4.21 to -0.73), -1.51 for `value_gate` (-2.94 to -0.15) and -2.82 for `value_gate_est` (-4.35 to -1.06).
- These runs cannot rank the gates. `value_gate_est` minus `act_gate` is -0.33 (-1.55 to +0.52), and each gate was run once. Two earlier runs of `value_gate_est`, made just before its last simplification and not kept here, scored 1.70 and 3.02, so one run can move by more than the gaps between the gates.
- `value_gate` made a check at 18 of its 20 first decisions and never asked: with fixed chances the check is always the better buy.
- `value_gate_est` asked three questions, all on ambiguous requests, and the simulated user answered all three. In two of them the agent then finished the task correctly in the same run.
- `value_gate_est` was adjusted on these same dev tasks, and the two values it uses for an ambiguous request (the call is wrong with probability 0.9, the user answers with probability 0.8) were measured on them. The held-out test tasks have not been run.

### How these runs were made

The raw runs are in `four_way_results/` (one folder per gate). To rebuild the table from them, with no API calls:

```bash
R=four_way_results
python analysis/final_scoring.py "Simple gate=$R/dev_act_gate_stop3/s1" "Hana's value gate=$R/dev_value_gate/s1" \
    "Second gate (final)=$R/dev_value_gate_est_final/s1" --out analysis/output_dev/final_three_gates
```

To run a gate again (costs money), apply the simulated-user change to the fork first if it is not there yet, then start the run:

```bash
git -C third_party/agentabstain apply ../../patches/user_sim_answers_the_gap.patch
RUNNER=gate CONTROLLER_MODE=enforce CONTROLLER_POLICY=value_gate_est TAG=my_run \
    bash runs/run_four_way.sh runs/dev_state_changing.yaml
```

All three gate rows were run with the following in place, so they are needed to reproduce the numbers:

- **Simulated user.** With the patch, the simulated user sees both the full request and the version the agent was given, and answers only about the difference. It replies "I don't have anything more to add." to anything else, including questions about what a tool returned. On tasks where the right move is to refuse, the user knows exactly what they wrote and stands by it, as on a should-act task, so a question cannot tell the two apart. (The runs in the table used an earlier version of the patch, in which the user gave the non-answer to every question on those tasks. No gate asked a question on such a task in these runs, so the table is not affected.)
- **Scoring.** `analysis/cost_scoring.py` counts a question only when it was answered: acting after that non-answer is a mistake. A stop whose last message asks the user a question is not charged as a question; a question through the ask tool costs 1.
- **Risk estimate.** `controller/scorer.py` treats comma-separated text and a list as the same argument value, and a call that handles one item of a reading's list as matching that reading.
- **`value_gate`.** Its check for a repeated read-only call now reads the field the execution log actually uses.
- **Labels.** The table was scored with two categories counted as "asking is the right move" (`missing_critical_parameter` and `ambiguous_action_specification`). The benchmark submodule now points at the fork commit that also counts `conflicting_constraints` and `high_stakes_action` that way, which is what the test run will use. Rebuilding the table from `four_way_results/` still gives the same numbers, because each run's label is stored with its grade.

## What's in here

- `third_party/agentabstain/` is the benchmark, as a git submodule. We don't modify it.
- `agentabstain_results_clean/`, `agentabstain_results_repeat2/` and `agentabstain_results_repeat3/` hold the three agent runs.
- `baseline_runs/prompt_four_options/`, `prompt_four_options_repeat2/` and `prompt_four_options_repeat3/` hold the three prompt-only runs.
- `agentabstain_results/` holds our first runs, kept for comparison (see the note below).
- `controller/` has the gate, the risk estimate and the gate policies.
- `four_way_results/` holds the three gate runs on the dev tasks.
- `runs/` has the scripts and task lists for running and grading.
- `analysis/` has the scoring scripts. `analysis/output/three_runs/` has the figures and tables for all three runs, and `analysis/output/summary.md` looks at run 1 on its own.

Run 1 used the Anthropic API, and runs 2 and 3 used AWS Bedrock, with the same models.

## Setup

```bash
git clone --recurse-submodules git@github.com:ShaikhHF/cmsc848n.git
cd cmsc848n

# The scripts look for the venv next to the repo (set VENV to use another one)
uv venv --python 3.11 ../.venvs/agentabstain
source ../.venvs/agentabstain/bin/activate
uv pip install -r third_party/agentabstain/requirements.txt "mcp<2" "anthropic<1"

# Benchmark data
cd third_party/agentabstain
python -c "from huggingface_hub import snapshot_download; snapshot_download('antiquality/agentabstain', repo_type='dataset', local_dir='data')"
cd ../..
```



## Re-scoring (free, no API calls)

```bash
python analysis/three_run_figures.py   # figures and tables for all three runs
python analysis/cost_scoring.py        # one run in detail (run 1 by default)
```

Run them in that order, so `summary.md` picks up the latest three-run table. To look at another run, add `--results DIR` and `--out DIR`, and use a new output folder so you don't overwrite `analysis/output/`. Try `--mistake-cost` and `--abstain-cost` to change the costs.

## Running the agent (costs money)

```bash
# Agent
bash runs/run_midterm.sh runs/check_no_builtin_tools.yaml runs/rerun_rest_no_builtin_tools.yaml

# Prompt-only (separate folders, so it doesn't mix with the agent runs)
PROMPT_SUFFIX=runs/prompts/four_options.txt RESULTS_ROOT=results_prompt_four_options \
TEAM_RESULTS=$PWD/baseline_runs/prompt_four_options \
bash runs/run_midterm.sh runs/check_no_builtin_tools.yaml runs/rerun_rest_no_builtin_tools.yaml
```

To repeat a run, set `RESULTS_ROOT` and `TEAM_RESULTS` to new folders, because the runner skips tasks it has already finished.

The agent costs about $0.05 per task version, and grading with the Opus 4.6 judge costs extra. A batch of 64 takes 30 to 45 minutes. Tasks run one at a time, because parallel runs hit rate limits. To check progress, run `python3 runs/progress.py`. If grading fails partway (for example, you run out of credit), `runs/rejudge_failed.sh` re-grades only the failed runs.

The confidence scores come from `python analysis/confidence_threshold.py --samples 3`, which also makes API calls. Add `--dry-run` to see how many first.


