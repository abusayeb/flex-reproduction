# FLEX reproduction + FLEX-V

**Paper PDF:** [Read the full paper (arXiv:2610.28893)](https://arxiv.org/pdf/2610.28893).

This is my code for reproducing the FLEX paper, *Flexible Language-Guided Representation Editing for Adaptive Robot Behavior* (Lee, Dennler, Sucholutsky, Bobu, CoRL 2026, arXiv 2610.28893). I have done the 2D navigation part only (KitchenWorld and LavaLand).

I have also added one change of my own, which I am calling FLEX-V. In FLEX-V, every Generalize edit is checked against the demonstrations first, and the user is asked only when the demonstrations are not enough to decide.

The report is sent separately as a PDF.

## Running the code

Python 3.10 or newer is needed. I have used Python 3.11.

Cloning the repo, create and activate a virtual environment, then install the dependencies:

```bash
git clone https://github.com/abusayeb/flex-reproduction.git
cd flex-reproduction
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
```

The requirements are numpy, scipy, matplotlib and pytest, plus pybullet for the robot window. `main.py` takes around one and a half minutes on my laptop.

You do not need Ollama or any API key. The `oracle` backend acts like a perfect LLM, and all the replies I got from the real models (Gemma 4 26B, Qwen 2.5 7B and 14B) are saved in `cache/`, so those runs just read from the cache.

## Running the real LLMs (without the cache)

If a reply is not in `cache/`, the code asks the model through Ollama and saves the reply there, so the next run reads it from the cache. For this, Ollama has to be installed and running.

1. Install Ollama from [ollama.com/download](https://ollama.com/download) (on macOS you can also use `brew install ollama`).
2. Start it and keep this terminal open:

   ```bash
   ollama serve
   ```

3. In a second terminal, download the models (Gemma 4 26B is about 16 GB):

   ```bash
   ollama pull gemma4:26b
   ollama pull qwen2.5:7b-instruct
   ollama pull qwen2.5:14b-instruct
   ```

4. Move the saved replies away, then run as usual:

   ```bash
   mv cache cache_saved
   python main.py op_errors table2
   ```

Part 2 (`op_errors`) uses all three models and Part 3 (`table2`) uses only Gemma 4. Parts 0, 1 and 4 do not use a real LLM.

If Ollama is not running or a model is missing, the code stops at once and says what to do. A run from scratch takes several hours on a laptop, and LLM replies can change a little between runs, so some numbers may show `MISMATCH`. To go back to my saved replies, run `rm -r cache && mv cache_saved cache`.

`main.py` runs everything in this order:

- Part 0 (`basics`): checks the IRL alone with fixed features, no LLM involved
- Part 1 (`table1`): Table 1 of the report
- Part 2 (`op_errors`): error rate of each operation (Figure 2)
- Part 3 (`table2`): Table 2, FLEX vs FLEX-V
- Part 4 (`figures`): saves the three figures into `report/`

For every number it prints `ok` if it matches the report, otherwise `MISMATCH` along with the value in the report. If all is fine, the last lines say `All numbers match the report.`

To run only one part, give its name, for example:

```bash
python main.py table1
```

To run the unit tests:

```bash
python -m pytest
```

## Robot-arm simulation (PyBullet)

You can correct a simulated **Franka Panda arm** in plain words and watch it change its path. The 9 x 9 grid is laid on a table. You type a correction in the terminal, the language model edits the robot's features with FLEX (Add, Generalize, Mask), MaxEnt IRL learns the weights from the person's 10 demonstrations, and the arm follows the new plan. Corrections build on each other.

It starts from the paper's own setup. The authors fix three things by hand: the words that describe each object (the stove and the kettle both have `heat_source`), the person's true preference (avoid every heat source), and the robot's starting features for each scenario (Table 2 of the paper's appendix). The correction is the paper's sentence, "Don't burn yourself on the stove." Everything else is up to the language model, through the paper's prompts: whether to add "stove", whether to generalize it to "heat source" (it may only pick a word from the objects' property lists), and what to mask.

```bash
pip install -r requirements.txt                # includes pybullet
ollama serve                                   # in another terminal; needs "ollama pull gemma4:26b"
python main.py robot                           # Gen. Only, layout 3 (Figure 1 of my report); type corrections
python main.py robot --demo                    # the paper's correction by itself, then the unseen layout
python main.py robot --scenario all --layout 2 --demo
python main.py robot --llm oracle              # instant answers, to try the window out
python main.py robot --live                    # always ask Gemma now: no saved answers are used or saved
python main.py robot --method flexv            # FLEX-V: if the demonstrations can't decide, it asks you
python main.py robot --code llm                 # Gemma writes the feature code itself, as in the paper
python main.py robot --mask paper              # the paper's Mask prompt instead of mine (see below)
python main.py robot --compare flex             # FLEX vs FLEX-V room (then --compare flexv), see below
```

`--scenario` is one of the paper's seven: `add`, `gen`, `mask`, `add+gen`, `add+mask`, `mask+gen`, `all`. Two more are mine: `kettle` (the person only cares about their own kettle) and `shortest` (the robot starts with only "goal", so it first takes a shortest path). The window keeps the robot's path from before the correction in grey and draws the new one in orange, and the banner shows both scores (1.00 is perfect). The person's real preference is hidden from the robot; it is only used to make the demonstrations and to score the path. Type `new` to try the unseen layout with a toaster, and `help` for the other commands.

On some layouts the robot's starting features already give a good path, so a correction changes little there (the paper averages over five layouts for this reason). Score before the correction, training / unseen layout:

| Scenario | layout 0 | layout 1 | layout 2 | layout 3 | layout 4 |
|---|---|---|---|---|---|
| add | 0.90 / 0.83 | 0.60 / 0.81 | 0.67 / 0.77 | 1.00 / 0.76 | 0.66 / 0.82 |
| gen | 0.97 / 0.95 | 1.00 / 0.85 | 1.00 / 0.79 | **0.67 / 0.79** | 0.74 / 0.96 |
| mask | 1.00 / 0.95 | 1.00 / 0.85 | 1.00 / 0.79 | 1.00 / 0.78 | 1.00 / 0.96 |
| add+gen | 0.97 / 0.95 | 0.66 / 0.91 | **0.71 / 0.65** | 0.94 / 0.74 | 1.00 / 0.81 |
| add+mask | 1.00 / 0.95 | 0.78 / 0.91 | 0.69 / 0.73 | 1.00 / 0.79 | 0.87 / 0.81 |
| mask+gen | 0.97 / 0.92 | 0.96 / 0.99 | 1.00 / 0.79 | **0.63 / 0.78** | 1.00 / 0.81 |
| all | 0.97 / 0.95 | 0.66 / 0.91 | **0.71 / 0.65** | 0.94 / 0.74 | 1.00 / 0.81 |

With the oracle, every bold case goes to 1.00 / 1.00 after the paper's correction.

The layout generator can put an object on the start or the goal: the unseen layout 2 has the fridge on the goal, and the unseen layout 22 has a hazard on the start. The window moves such an object to the nearest free cell (`tidy` in `sim/robot.py`), so the layout 2 unseen scores above differ from `results/robot_*.md`. The experiments and the report keep the generator as it is, so their numbers still match. Mask Only never changes the score on the training layout: the extra fridge feature does no harm there, and Mask only matters for keeping the features small.

**The averaged experiment.** `python -m scripts.run_robot ollama:gemma4:26b` runs every one of the paper's seven scenarios on all five layouts with the paper's sentence, the same way the window does, and writes `results/robot_ollama_gemma4_26b_t0.0.md` (every run is listed there). `python -m scripts.run_robot` does the same with the oracle. The first Gemma run took 3.1 hours; now it replays from `cache/` in seconds, and so does any of these 35 cases in the window. Mean ± standard error over the five layouts:

| Scenario | Before (training) | Gemma 4 (training) | Oracle (training) | Before (unseen) | Gemma 4 (unseen) | Oracle (unseen) | Gemma exact edit | Gemma avoids the heat |
|---|---|---|---|---|---|---|---|---|
| Add Only | 0.77 ± 0.08 | 0.99 ± 0.00 | 1.00 ± 0.00 | 0.80 ± 0.02 | 0.92 ± 0.04 | 0.87 ± 0.04 | 0/5 | 5/5 |
| Gen. Only | 0.88 ± 0.07 | 0.76 ± 0.08 | 1.00 ± 0.00 | 0.87 ± 0.04 | 0.84 ± 0.04 | 1.00 ± 0.00 | 1/5 | 1/5 |
| Mask Only | 1.00 ± 0.00 | 0.98 ± 0.02 | 1.00 ± 0.00 | 0.86 ± 0.04 | 0.96 ± 0.02 | 0.87 ± 0.04 | 0/5 | 5/5 |
| Add+Gen. | 0.85 ± 0.07 | 0.83 ± 0.09 | 1.00 ± 0.00 | 0.74 ± 0.12 | 0.89 ± 0.03 | 0.97 ± 0.02 | 0/5 | 3/5 |
| Add+Mask | 0.87 ± 0.06 | 0.97 ± 0.02 | 1.00 ± 0.00 | 0.85 ± 0.04 | 0.90 ± 0.04 | 0.87 ± 0.04 | 1/5 | 5/5 |
| Mask+Gen. | 0.91 ± 0.07 | 0.93 ± 0.05 | 1.00 ± 0.00 | 0.86 ± 0.04 | 0.95 ± 0.01 | 1.00 ± 0.00 | 4/5 | 4/5 |
| All Three | 0.85 ± 0.07 | 0.83 ± 0.09 | 1.00 ± 0.00 | 0.74 ± 0.12 | 0.89 ± 0.03 | 1.00 ± 0.00 | 3/5 | 3/5 |

"Exact edit" means Gemma ended with exactly the features the paper expects (Table 2). It is a strict test: where there is no kettle, Gemma often writes "heat source" instead of "stove", which marks the same single object, and it sometimes keeps the harmless fridge feature. "Avoids the heat" counts those as right: the goal is kept and every hot object in the room is covered. Gemma does well when only Add or Mask is needed (it even beats the oracle on the unseen layout, because "heat source" also covers the toaster there, while the paper's expected "stove" does not). It does worst when the stove is already a feature and must be generalized to "heat source" (Gen. Only, 1/5): there it usually generalizes and then masks the new feature away, or drops the stove, and the robot ends with only "goal". In Add+Gen. and All Three it fails on layouts 1 and 3 the same way. These are Gemma 4's results; the paper used GPT-4o.

**Feature code, and why the window uses a template.** In the paper the language model also writes each feature's Python code. Gemma's code for "heat source" uses the plain average distance to all hot objects, with no limit, so the robot is pulled towards the far edge of the table instead of keeping a safe distance from each hot object, and the result depends on where things happen to be. I tested this on 100 random layouts (96 valid), with the features Gemma picks for the paper's sentence ("goal", "heat source"):

| Feature code | Training layout (mean, worst) | ≥ 0.95 | Unseen layout (mean, worst) | ≥ 0.95 |
|---|---|---|---|---|
| Gemma's own code | 0.96, 0.79 | 65/96 | 0.89, 0.25 | 37/96 |
| The distance template | 1.00, 1.00 | 96/96 | 1.00, 0.97 | 96/96 |

So the robot window uses `--code template` by default: the language model still decides everything FLEX decides (which feature to add, what to generalize it to, what to mask) through the paper's prompts, but the code for "distance to objects with property P" is one checked template (the same one used for the person's true preference). This works on any layout, including ones you change with `place`. `--code llm` uses Gemma's own code, as in the paper. With the template, the averaged experiment (`python -m scripts.run_robot ollama:gemma4:26b template`, `results/robot_ollama_gemma4_26b_t0.0_template.md`) gives 1.00 on the training layout in every run where Gemma picked the right features; the runs that still fail (Gen. Only, and layouts 1 and 3 of Add+Gen. and All Three) fail because Gemma masked away or never made the heat-source feature, not because of the code.

**Mask by intent (my change, not the paper's).** With the paper's Mask prompt, Gemma often undoes Generalize. In Gen. Only, Generalize correctly turns "stove" into "heat source", then Mask drops it, and the robot is left with only the goal (4 of 5 layouts). The paper's Mask prompt says to keep only features "that refer specifically to the object mentioned in the instruction". The correction names the stove, and "heat source" also covers the kettle, so Gemma treats it as too broad. In the cache, Gemma kept "heat source" in all 23 Mask answers where the room had no kettle, and dropped it in 12 of 23 where it had one. This also happens with Gemma's default thinking, so it is not caused by my thinking setting.

My Mask (`flex/prompts_ours.py`) gives Mask the person's intent, which FLEX already asks for in the Generalize step ("avoid getting burned"), and asks it to judge each feature by that intent rather than the exact words. On Gen. Only layout 3, Gemma now keeps "heat source": 0.64 → 1.00 on the training layout and 0.76 → 1.00 on the unseen one. The window uses this by default; `--mask paper` switches back. The paper's prompts in `prompts.py` are untouched, and every number in the report and in `results/rq1_*` uses them. Averaged over the same 35 runs (template code, same thinking setting), the robot avoids the heat in 31 of 35 runs instead of 26:

| Scenario | Paper's Mask: avoids the heat | Mask by intent | Training score (paper's → mine) |
|---|---|---|---|
| Add Only | 5/5 | 4/5 | 1.00 → 0.93 |
| Gen. Only | 1/5 | 5/5 | 0.76 → 1.00 |
| Mask Only | 5/5 | 5/5 | 1.00 → 1.00 |
| Add+Gen. | 3/5 | 4/5 | 0.85 → 0.93 |
| Add+Mask | 5/5 | 5/5 | 1.00 → 1.00 |
| Mask+Gen. | 4/5 | 4/5 | 0.95 → 0.95 |
| All Three | 3/5 | 4/5 | 0.85 → 0.93 |

Three of the four misses left are Generalize keeping "stove" while a kettle is in the room; the fourth (Add Only, layout 4) is my Mask dropping the heat feature, so it is not perfect either. Commands: `python -m scripts.run_robot ollama:gemma4:26b template` (paper's Mask) and `python -m scripts.run_robot ollama:gemma4:26b template key-steps intent` (mine); results in `results/robot_ollama_gemma4_26b_t0.0_template.md` and `..._template_mask_intent.md`.

**FLEX-V in the window also checks Mask (my extension, not in the report).** If Mask removes a feature that the person's demonstrations clearly still need, FLEX-V puts it back. Example: on Gen. Only layout 3 with the goal moved to (5, 8), "stay away from my kettle" makes Gemma add "kettle" and mask "stove", although the person avoids every heat source (0.83 → 0.62 with FLEX). FLEX-V sees the demos still keep away from the stove, keeps it, and scores 1.00. The report's FLEX-V (`flex/flexv.py`) checks only Generalize.

**FLEX vs FLEX-V in one room.** `sim/layouts/flex_vs_flexv.json` puts the stove in the middle of the robot's way and the kettle to the side; the robot starts knowing only the goal. With `--compare flex` (oracle, robot starts with only the goal), "Don't burn yourself on the stove." gives "heat source" and the path goes wide around both. With `--compare flexv` (an oracle that always generalizes, and FLEX-V), "Stay away from my kettle." is generalized to "heat source", FLEX-V finds the demonstrations fit "kettle" better and keeps it, and the path goes straight past the stove. Both score 1.00.

You can also set the layout by hand. Positions are `x y`, both 0 to 8; in the window (and in `map`) x runs from the bottom of the table up and y from left to right:

```text
map                      the grid as text
place kettle 3 4         move an object (stove, kettle, fridge, toaster)
start 0 0                move the start;  goal 8 8  moves the goal
remove fridge            take an object off the table
save my_layout.json      save both layouts;  load my_layout.json  loads them
```

A layout is checked before it is used. When the training layout changes, the person gives 10 new demonstrations and the robot learns from them again. To start from a saved layout: `python main.py robot --layout-file my_layout.json`.

**The wording matters for Gemma 4.** In my `shortest` setup (only "goal" at the start, layout 3), the paper's sentence made Gemma add "stove" but not generalize it (0.67 on the training layout, 0.79 on the unseen one). Four sentences that hint at heat in general all gave "heat source" and 1.00 on both: "Stay away from hot things like the stove.", "Don't burn yourself on the stove or anything else hot.", "Don't go near anything hot, like the stove." and "The stove is hot, so keep away from it and from anything else that heats up." Use `--say` to try your own.

**Speed.** A new correction takes a few minutes with Gemma 4 on a laptop. Gemma only thinks first for Generalize and Mask, where it matters (`--think all` or `--think none` to change that). Its thinking is capped at 7,000 tokens; if it hits the cap, the question is asked again without thinking, so the window never hangs. Every answer is saved in `cache/`, so a correction you have tried before is instant.

The arm is moved by inverse kinematics along the planned path. Planning and learning happen on the grid, as in the paper's 2D navigation experiments; this is not the paper's RQ2 arm experiment.

## Where the outputs go

- Table 1: `results/rq1_oracle_t0.0_d10.md` and `.json`
- Figure 2: `results/op_errors_*`
- Table 2: `results/ext_*`
- Figures: `report/fig_*.png`

The `.md` files have the summary tables. The `.json` files have the full details of every run (which features were chosen, the learned weights and the complete LLM log).

## Files

```text
flex/
  config.py       constants (grid size, reward weights, delta) and paths
  world.py        objects, corrections, random layouts
  features.py     features written as Python code, computed for every cell
  irl.py          planning and MaxEnt IRL
  prompts.py      prompts copied as it is from the paper
  prompts_ours.py my Mask-by-intent prompt (not the paper's)
  llm.py          Ollama / OpenAI clients with caching, and the oracle
  editing.py      Add, Generalize, Mask, FLEX and the baselines, and my Mask by intent
  flexv.py        my change (FLEX-V)
  scenarios.py    the 7 RQ1 scenarios and the personal preference ones
  experiment.py   runs one experiment and makes the result tables
  viz.py          drawing the layouts
main.py           runs everything
scripts/          run_rq1, run_op_errors, run_ext, make_figures
sim/              robot-arm simulation in PyBullet (scene.py draws it, robot.py runs it)
tests/            unit tests
cache/            saved LLM replies
results/          outputs of the experiments
```

## Things I had to decide myself

Some details are not given in the paper, so I have chosen these:

- The start is in the top-left 3x3 block, the goal is in the bottom-right 3x3 block, and the objects are placed on different cells of the middle 5x5 area. The object properties in LavaLand are my own.
- True reward = -1 x (distance to goal) + 8 x (distance to the hazard, capped at 3).
- Every path has exactly 17 states and has to end at the goal. Because of this, planning and IRL can be done exactly.
- In scenarios where Generalize is not needed, I have removed the second hazard from the layout.
- ALGAE is taken as only the Add step of FLEX (no contrastive demonstrations).
- If the feature code from the LLM crashes or is not additive, I use a template feature for the same property and count it as a fallback.

## Not done yet

- Full Table 1 with a real LLM
- Running GPT-4o itself
- RQ2 on the Franka arm
