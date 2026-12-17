<h1 align="center">ETA-JEPA</h1>

<p align="center">
  <strong>Grid9 from frames, up to the best possible score.</strong><br>
  A small JEPA world model and a planner, with an audit of how much of the score is learning.
</p>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python 3.10 or newer"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/pytorch-2%2B-ee4c2c" alt="PyTorch 2 or newer"></a>
  <a href="https://github.com/HappyFox001/CleanJepa"><img src="https://img.shields.io/badge/benchmark-CleanJepa%20Grid9-257de0" alt="Benchmark: CleanJepa's Grid9"></a>
  <a href="https://github.com/plouis01/wmaudit"><img src="https://img.shields.io/badge/audited%20with-wmaudit%200.4.0-f47230" alt="Audited with wmaudit 0.4.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-101828" alt="MIT licence"></a>
</p>

<p align="center">
  <a href="#result"><strong>Result</strong></a> &middot;
  <a href="#the-bar-set-before-the-first-run"><strong>The bar</strong></a> &middot;
  <a href="#how-it-works"><strong>How it works</strong></a> &middot;
  <a href="#what-each-part-contributes"><strong>Ablations</strong></a> &middot;
  <a href="#it-cannot-read-a-maze"><strong>Mazes</strong></a> &middot;
  <a href="#reading-a-maze-from-the-frame"><strong>With a map</strong></a> &middot;
  <a href="#what-this-does-not-show"><strong>Limits</strong></a> &middot;
  <a href="#reproduce"><strong>Reproduce</strong></a>
</p>

<p align="center">
  <a href="assets/grid9-memory.png"><img src="assets/grid9-memory.png" width="720" alt="Bar chart of ten Grid9 benchmarks with 1,000 tasks each. ETA-JEPA reaches the best possible score on all ten. A table of its training frames, with the same planner but no learning, keeps up on seven. It falls short on three: 97.7% against 100% on L3, 18.8% against 100% on L2, and 0% against 97.5% on L2 with far goals."></a>
</p>

<p align="center"><sub>Tasks solved of 1,000 per benchmark. The counts are in the table of <a href="#result">Result</a>
and in <a href="results/audit.md">results/audit.md</a>.</sub></p>

A JEPA world model and a planner for the six Grid9 worlds of [CleanJepa](https://github.com/HappyFox001/CleanJepa). It
learns from the frames and actions of each level's published training data: no rewards, no states, no decoder.
[wmaudit](https://github.com/plouis01/wmaudit) then scores it on 1,000 fresh tasks per benchmark, next to its policies
that learn nothing and to the best possible policy.

It was built after a post on X of 13 December 2026 that called JEPA solved, and after
[open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa), an unofficial reconstruction, which reports 57.5% on
40 LIBERO tasks with 10 demonstrations per task, and 51.7% with 20. It tests neither. It asks a smaller question, where
solved has an exact meaning: Grid9's worlds are small enough to compute the best possible score, so there is a ceiling
to reach, and wmaudit measures how much of a score memory alone explains.

> [!IMPORTANT]
> That is the only sense in which anything is solved here. ETA-JEPA says nothing about robots, LIBERO or large models.

## In short

- **It reaches the ceiling.** On all ten benchmarks, the agent solves as many tasks as the best possible policy: every
  task that can be solved, up to the luck of the slips in L4.
- **Most of that is not learning.** A table of the training frames, planned on in the same way, does as well on seven
  of the ten, and so does wmaudit's own lookup that plans on the recorded moves. The world model is needed where no
  frame repeats (L2, with nearby and with distant goals) and for the states of L3 that the training data lacks.
- **Training is a lottery on L2.** 3 of 10 initialisations never find the agent. The training loss shows it, so
  `train.py` now starts such a run over. The audited models are first attempts with seed 0.
- **It cannot read a maze.** Of the walls, the encoder passes on only their mean position, so doors in rows 1 and 7
  look the same to it as doors in rows 7 and 1. With both doors moved, the audited models solve every task within a
  room and 1 of the 135 that lead through a door. Trained on 60 mazes, the method solves 8 of 118. More data cannot
  fix that.
- **With a map of the frame, it finds doors that moved.** This came after the audit. The predictor of the model of 60
  mazes is shown what a map of the frame has next to the agent. It then solves 116 of those 118 tasks, all that can be
  solved, and 117 of 117 in 21 mazes that it was never shown, where a table of its training frames solves 3. Three
  training runs agree on that. In mazes of other shapes they do not: around walls in other columns they solve 122, 127
  and 128 of 129 tasks through a door, around walls that lie across 84, 78 and 17 of 135, and around a single wall 98,
  98 and 14 of 98. In the third run, the encoder no longer says where the agent is.
- **The idea is not new.** AC-State ([Lamb et al., 2022](https://arxiv.org/abs/2207.08229)) already trained an encoder
  with a multi-step inverse model and planned on a graph of the states that it found.

## Result

<p align="center">
  <img src="assets/levels.png" width="840" alt="A frame of each of Grid9's six worlds: 9x9 boards with a blue agent. L0 is empty. L1 has two walls with a door in each. L2 is that maze with a red square that drifts and a floor of flickering colours. L3 has a green block to push. L4 and L5 look like L0: in L4 half of all moves slip, and in L5 a gust of hidden wind may follow a move.">
</p>

<p align="center"><sub>Grid9's six worlds, as a model gets them: 72x72 pixels. L4 and L5 look like L0, because what
sets them apart does not show in a frame.</sub></p>

Tasks solved of 1,000 fresh ones per benchmark (20 draws of 50, with wmaudit's seeds). The `-far` benchmarks have the
distant goals of CleanJepa's `eval_plan.py --far`. The first four columns learn nothing, and the last one knows the
rules.

| Benchmark | Random moves | Lookup (pixels) | Lookup (state) | Table of the training frames | ETA-JEPA | Best possible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| grid9-l0 | 123 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| grid9-l1 | 186 | 996 | 1,000 | 1,000 | 1,000 | 1,000 |
| grid9-l2 | 186 | 241 | 1,000 | 188 | 1,000 | 1,000 |
| grid9-l3 | 51 | 687 | 880 | 977 | 1,000 | 1,000 |
| grid9-l4 | 96 | 902 | 906 | 1,000 | 999 | 999 |
| grid9-l5 | 287 | 999 | 999 | 1,000 | 1,000 | 1,000 |
| grid9-l0-far | 0 | 185 | 997 | 1,000 | 1,000 | 1,000 |
| grid9-l1-far | 0 | 101 | 313 | 975 | 975 | 975 |
| grid9-l2-far | 0 | 0 | 319 | 0 | 975 | 975 |
| grid9-l4-far | 0 | 190 | 334 | 976 | 985 | 978 |

On eight benchmarks the agent solves exactly the tasks that the best possible policy solves. On the two mazes with
distant goals, those are the 975 that can be solved within the budget. In L4 half of all moves slip, so chance decides
some tasks: the best policy is expected to solve 998.4 and 974.8 of the two lists of tasks. With distant goals the
agent solved 985, which no policy can be expected to do. That is luck: on 3,000 other tasks of that benchmark, it
solved 2,929 where 2,926.2 are expected.

### What memory explains

The two lookups in the table above copy recorded pieces of episodes, one action at a time. wmaudit had no others when
the audit first ran, with its version 0.2.0. A table of the training frames remembers more (`table.Table`): every
distinct frame is a state, the recorded moves say where each move led from it and how often, and the agent's dynamic
programming picks the moves. It learns nothing and has no encoder. It was added after the audit, as a reference, and
is not part of the bar.

On seven benchmarks it solves as many tasks as the agent, give or take the slips of L4 (1,000 against the agent's 999
there, and 976 against 985 with distant goals, where the best policy is expected to solve 974.8). The frames of those
levels repeat exactly: the 60,000 training frames of L0, L4 and L5 are 81 distinct ones, and those of L1 are 65. So the
training data already holds a model of those levels, every state and what each move does there, and reaching their
ceiling takes planning, not learning. The world model adds something on the other three:

- **L2, with nearby and with distant goals.** The background flickers and a distractor drifts, so no two of the 60,000
  training frames are alike, and no frame of a task is among them. The table has nothing to plan on and moves at
  random: 188 of 1,000 tasks, and 0 with distant goals. The agent solves 1,000 and 975, all that can be solved.
- **L3.** The training data shows 4,581 of the 6,480 states. 33 of the 1,000 tasks start or end at a frame that it
  lacks. The agent solves all 33. The table solves 19: 17 of the 19 that start at such a frame, where it moves at
  random until it meets a frame that it knows, and 2 of the 14 that end at one, by chance. On 9 more tasks it knows
  both frames, but too little of what lies between them. In all, 977 to the agent's 1,000.

So reaching the ceiling shows two things about the learned model: it ignores what the actions do not move, and it
places states that it has never seen. The rest is memory and planning.

Since its version 0.3.0, wmaudit has such a reference of its own, `lookup with planning`: frames that are identical in
a view are one state, and it plans on the recorded moves. The audit was run again with wmaudit 0.4.0 to bring it into
the report (see [Reproduce](#reproduce)). Tasks solved of the same 1,000 per benchmark:

| Benchmark | Table of the training frames | Lookup with planning (pixels) | Lookup with planning (state) | ETA-JEPA |
| --- | ---: | ---: | ---: | ---: |
| grid9-l0 | 1,000 | 1,000 | 1,000 | 1,000 |
| grid9-l1 | 1,000 | 1,000 | 1,000 | 1,000 |
| grid9-l2 | 188 | 186 | 1,000 | 1,000 |
| grid9-l3 | 977 | 978 | 998 | 1,000 |
| grid9-l4 | 1,000 | 1,000 | 1,000 | 999 |
| grid9-l5 | 1,000 | 1,000 | 1,000 | 1,000 |
| grid9-l0-far | 1,000 | 1,000 | 1,000 | 1,000 |
| grid9-l1-far | 975 | 975 | 975 | 975 |
| grid9-l2-far | 0 | 0 | 975 | 975 |
| grid9-l4-far | 976 | 974 | 974 | 985 |

- **With the images, it is the table again.** The two were written apart, and solve the same tasks on seven
  benchmarks. On the other three their counts are two tasks apart at most: on L2, where both move at random, and on
  L3 and on L4 with distant goals, where chance decides a few tasks.
- **With the true states, it solves L2 as well:** 1,000 tasks, and 975 with distant goals. Those states leave out the
  flicker and the distractor. So what the model adds on L2 is to find the state in the frame: once the states are
  known, planning on the recorded moves does the rest. On L3 it solves 998: there it is also told that only the block
  has to arrive, which a goal frame does not say. wmaudit's report finds no clear difference between this lookup and
  the agent on any of the ten benchmarks.
- **wmaudit's lookup flag is now raised on all ten benchmarks.** It says that memory covers more than half of the way
  from the floor to the ceiling. On grid9-l1-far, grid9-l2-far and grid9-l4-far only the lookups that plan raise it:
  those that copy solve 334 of the 1,000 tasks at most there.

### CleanJepa's published tasks

On the 50 tasks of CleanJepa's published results (seed 0), run through CleanJepa's own loop, against the best of its
eight published scores per level. Those models were trained and planned with CleanJepa's scripts, and are not ours:

| Level | ETA-JEPA | Best published model |
| --- | --- | --- |
| grid9-l0 | 50 of 50 | 44 of 50 (DINO-WM) |
| grid9-l1 | 50 of 50 | 36 of 50 (INTACT (CEM)) |
| grid9-l2 | 50 of 50 | 31 of 50 (DINO-WM) |
| grid9-l3 | 50 of 50 | 28 of 50 (INTACT (CEM)) |
| grid9-l4 | 50 of 50 | 43 of 50 (LpWM, INTACT (direct)) |
| grid9-l5 | 50 of 50 | 50 of 50 (INTACT (direct)) |

No scores are published for distant goals. There the agent solves 50, 50, 50 and 47 of CleanJepa's 50 tasks on L0, L1,
L2 and L4.

The full report, with intervals and wmaudit's checks, is in [results/audit.md](results/audit.md).

## The bar, set before the first run

On every benchmark:

1. where the lookup that sees the images solves fewer tasks than the best possible policy, the agent solves more than
   that lookup (McNemar's exact test on the same tasks, p < 0.05 after Holm's correction);
2. the agent is within 2 percentage points of the best possible policy.

By the letter, the bar is cleared on 8 of 10 benchmarks.

The second test passes on all ten: the agent is never below the best possible policy by a single task.

The first test passes on seven benchmarks, with p < 0.001 each: every one where the lookup leaves room. It does not
apply to grid9-l0, where the lookup solves everything. It fails on grid9-l1 and grid9-l5. There the lookup solves 996
and 999 of 1,000 tasks, and the agent all 1,000: 4 tasks to 0 and 1 to 0 (p = 0.25 and p = 1). No agent could pass a
test of significance against 99.6%, so the test asked for more than 1,000 tasks can show. It was written before the
first run and stands as written.

The lookup of the first test is wmaudit's `lookup (pixels)`, which copies: the only lookup with the images that wmaudit
had when the bar was written. Its lookup that plans came later, and the bar was not moved to it. Against that one,
wmaudit's report finds the agent better on three benchmarks (L3, and L2 with nearby and with distant goals) and no
clear difference on the other seven.

How the numbers were kept honest:

- The model trains on frames and actions. The true states are used in `diagnose.py`, in the tests and in the
  diagnostics quoted below, to check what a model learned, and nowhere in training or planning.
- Everything was developed on tasks of other seeds (`diagnose.DEV_SEEDS`). The tasks of the audit were first played
  on 15 December 2026, with the models in `runs/`, which have not been trained again since. Two days later the same
  models played them a second time, only to move the report to wmaudit 0.4.0 (see [Reproduce](#reproduce)): every
  task came out as before.
- Every training run up to the audit used seed 0, the default. No seed was picked.
- One method and one set of settings for all six levels, and one model per level, as in CleanJepa's own results.
- No task learns from another: each plans on its own copy of the agent's graph (`policy.Run`).
- wmaudit's policies are run again on the same tasks, and solve exactly as many as in wmaudit's own reports of Grid9
  (`reference/wmaudit-grid9*.json`).
- Six things came after the audit, and none changes the audited models or their moves: the table of the training
  frames, which then played the audit's tasks; the rule that starts a failed training run over (see below); the
  variants below, on development tasks; the other mazes below, which are not among Grid9's tasks; the map of the
  frame, which only a model for those mazes has; and the second run of the audit, which brought wmaudit's lookups
  that plan into its report.

## How it works

<p align="center">
  <a href="assets/method.png"><img src="assets/method.png" width="840" alt="Diagram of the method. A frame of 72x72 pixels goes to the encoder, whose 16 detectors report where things are. An inverse model, which has to tell which move was made, trains the encoder. The latent state keeps the 2 to 4 directions that tell states apart. The planner reads arrival times off a graph of the states and gives a move. It asks the predictor, which proposes 6 next states for a state and a move, each with its chance. A map of the frame, added after the audit, shows the predictor what is next to the agent."></a>
</p>

1. **An encoder that says where things are** (`model.Encoder`). The frame is cut into patches of 8x8 pixels. Sixteen
   detectors score every patch, and each reports the mean position of the patches under a softmax of its scores: a
   spatial softmax, the layer that the encoder of open_solved_jepa ends with. The latent state is a linear map of those
   positions, 16 numbers. So something that moves across the frame moves the latent state along a straight line.
2. **A multi-step inverse model in place of SIGReg** (`model.jepa_loss`). The predictor's loss alone lets the encoder
   map every frame to one point. LeWM adds SIGReg, which asks for latent states spread like a Gaussian in every
   direction, and anything that varies in the frames serves for that. Here the encoder has to tell which action was
   taken at a frame, from the latent states of that frame and of one to four steps later, with noise added to both.
   That only asks for what actions change: the agent, and the block that it pushes. The drifting distractor and the
   flicker of L2 earn nothing, and the predictor's loss charges for them. That multi-step inverse models keep what an
   agent controls and drop the rest is known from AC-State ([Lamb et al., 2022](https://arxiv.org/abs/2207.08229)).
3. **A latent space scaled by what tells states apart** (`train.directions`). The encoder keeps things by as much as
   the losses reward them: in L3, a cell of the block moves the latent state 28 to 40 times less than a cell of the
   agent. So after training, the frames of the training data are grouped into distinct states. A few steps later, an
   episode is either in the state that it was in or in another one, so the distances between frames a few steps apart
   fall into two groups, and half the shortest distance of the far group is the threshold
   (`train.same_state_distance`). A discriminant analysis with those states as classes then keeps the directions along
   which states differ at least 10,000 times more than the frames of one state do, and scales each to a variance of 1.
   That finds 2 directions on five levels and 4 on L3, and 81, 65, 65, 4,581, 81 and 81 states, without being told
   what a state is. In L3, a cell of the block then moves the latent state as far as a cell of the agent.
4. **A predictor with several hypotheses** (`model.Predictor`, `model.rollout_loss`, `train.refine`). In L4 a move
   slips half the time, and in L5 a gust may follow it, so the predictor proposes 6 next states with a probability
   each. They share what happened in proportion to how well they fit it, within a width that shrinks during training:
   at first all fit the mean of the outcomes, then they move apart, each to the outcome nearest to it. The predictor
   that plans is fitted to the latent states once the encoder no longer changes, as in DINO-WM and V-JEPA 2-AC.
5. **A planner that reads arrival times off a graph** (`plan.Graph`, `policy.Run`), which gave the method its name.
   Latent states closer than the threshold are the same node. The graph holds the states that a task's frames show and
   those that the predictor imagines one move beyond, and it starts with the states of the training frames. On that
   graph, the chance to arrive at the goal within k steps follows exactly from the chance within k - 1 steps one move
   further. The agent takes the move most likely to arrive in the steps left, and among equals the one expected to
   arrive soonest. No optimiser, no samples, no cost in the latent space. AC-State planned on such a graph before.

### Closest earlier work

AC-State ([Lamb et al., 2022](https://arxiv.org/abs/2207.08229)) has both halves of this method. It trains an encoder
with a multi-step inverse model, which keeps what the agent controls and drops the rest. And it plans on a graph of
the states that it finds: its latent states are discrete, it counts the recorded moves between them, and Dijkstra's
algorithm on those counts takes it to states that it has rarely seen, to explore a maze. So parts 2 and 5 are
AC-State's ideas. What differs here:

- The latent states are continuous, and a threshold found from the data decides which of them are the same (part 3).
- The moves between states come from a learned predictor, not from counts. It also places states that the training
  data never shows, which solves the last tasks of L3, and it invents a few that do not exist (see below).
- The goals are images, and where chance decides what a move does (L4 and L5), the plan is for the best chance to
  arrive in the steps left.

The spatial softmax of part 1 is the layer that the encoder of open_solved_jepa ends with. No code of
open_solved_jepa is used here. Fitting the predictor once the encoder no longer changes (part 4) follows DINO-WM and
V-JEPA 2-AC.

## What each part contributes

Tasks solved of 200 fresh ones per benchmark (development seeds). An empty cell: not run there.

|  | L0 | L1 | L2 | L3 | L4 | L5 | L0, far | L1, far | L2, far | L4, far |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| The method as it is | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 195 | 195 | 195 |
| An encoder without keypoints | 200 |  | 39 | (1) |  |  | 200 |  |  |  |
| No rescaling of the latent space | 200 |  |  | (2) |  |  |  |  |  |  |
| SIGReg in place of the inverse model | 200 |  | (3) |  |  |  |  |  |  |  |
| One hypothesis |  |  |  |  | 200 | 200 |  |  |  | 158 |
| Graph without the states of the training data |  |  |  | 200 |  |  | 200 |  |  | 196 |
| Shooting, by the distance at the end | 24 | 23 |  | 88 |  |  | 50 | 8 |  | 17 |
| Shooting, by the distance along the way | 200 | 199 |  | 127 |  |  | 200 | 48 |  | 14 |
| No world model: a table of the training frames | 200 | 200 | 35 | 197 | 200 | 200 | 200 | 195 | 0 | 194 |
| Trained again, from seed 1 | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 195 | 195 | 193 |
| Trained again, from seed 2 | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 195 | 195 | 194 |
| Seed 1, kept though its encoder found nothing |  |  | 45 |  |  |  |  |  | 0 |  |
| Seed 2, kept though its encoder found nothing |  |  | 37 |  |  |  |  |  | 0 |  |
| The best possible policy, which knows the rules | 200 | 200 | 200 | 200 | 200 | 200 | 200 | 195 | 195 | 194 |

- (1) Not played: 53,515 states in the graph one move from the 4,581 of the training data.
- (2) Not played: 56,789 states in the graph one move from the 4,581 of the training data.
- (3) Not played: 47,001 distinct states among the 60,000 training frames.

What the rows show:

- **Keypoints.** On the empty board any encoder does. On L2, an encoder without keypoints never finds the agent: its
  inverse model still guesses after 500 steps with each of ten seeds, and the run in the table, trained to the end,
  plays like random moves. On L3 it finds the 4,581 states, but along 16 directions where the keypoints leave 4, and
  what the predictor expects after a move then misses the states by more than the threshold that makes two latent
  states one: 53,515 states one move from the 4,581, and nothing to plan on.
- **Rescaling.** Without it, L3 cannot be planned on either: 56,789 states one move from the 4,581. A cell of the
  block moves the unscaled latent state so little that the threshold is 0.013, and the predictor is off by 0.07. On
  L0, where only the agent moves, rescaling changes nothing.
- **The inverse model.** With SIGReg in its place, the encoder keeps the distractor of L2: it finds 47,001 distinct
  states among the 60,000 frames. Of the variance of its latent states, 39% is linear in the agent's position and 46%
  in the distractor's. With the inverse model that is 100% and 0.1% (a diagnostic with the true states). On L0, SIGReg
  does as well.
- **Several hypotheses.** One is enough in L4 and L5 with nearby goals. With distant goals in L4 it costs 37 tasks.
- **The states of the training data in the graph.** Not needed on the three benchmarks tried: without them, a task's
  graph grows from its own frames, and the scores are the same. The planner does not lean on remembered states.
- **Dynamic programming on a graph.** Shooting uses the same world model and tries all 3,125 sequences of five moves.
  Scored by the distance at the end of the rollout, it fails everywhere: once the goal is within five moves, going
  there now and going there later cost the same, so it waits or wanders. Scored by the distance along the way, it
  equals the graph on the empty board and nearly in the maze with nearby goals. It falls behind where the straight
  line in the latent space is not the way: in the maze with distant goals, in L3, and in L4 with distant goals, where
  the best moves are those whose slips help too.
- **No world model.** The table of the training frames, as in the audit: all that can be solved where frames repeat,
  197 of 200 in L3, and random moves in L2.
- **The ceiling.** The best possible policy solves 195, 195 and 194 of the tasks with distant goals in L1, L2 and L4,
  so the method is at the ceiling on these tasks as well. A task or two in L4 is the slips.

## Other initialisations

The audit is of one training run per level, all with seed 0. Trained again from seeds 1 and 2, the method scores the
same on the development tasks (the two rows above; a task or two in L4 with distant goals is the slips). But on L2 it
only does so with a rule that was added after the audit.

Without that rule, both seeds fail on L2: 45 and 37 of 200 tasks, and 0 of 200 with distant goals, like random moves.
In those runs the inverse model still guesses when training ends: its loss is 1.609, the logarithm of the five moves.
The encoder never learned where the agent is. In the first steps of training with seeds 0 to 9 (500 steps on L2, 250
on the other levels), the same happens with seeds 1, 2 and 7 on L2, and with no seed on the other five levels.

The cause is in the initial weights. Before training, a detector's keypoint follows whatever stands out in the frame.
In the seven seeds that train, at least one keypoint follows the agent: 47% to 100% of the variance of one of its
coordinates is linear in the agent's position. In the three that fail, none does: 6% to 27% (a diagnostic with the
true states). The inverse model then has too little to start from, and the encoder is never asked for more.

The failure shows in the training loss, without a task or a state. So `train.learn` now trains again from other
weights when the loss of the inverse model ends above 90% of the loss of guessing. Runs that work end at 45% to 75%
of it. From seeds 1 and 2, L2 then takes a second attempt, and scores 200 and 195, like the audited model. The audited
models were trained before the rule existed. Each is a first attempt with seed 0, the only seed used until then, and
each passes the rule's check.

So on L2, three initialisations in ten fail, and the audited run was one of the seven that do not. More detectors
might make a first attempt safer. That was not tried: the method is the one that was audited.

## It cannot read a maze

The models reach the ceiling of the maze that they were trained in. They do not know what a wall is, and they cannot
see where a door is. `mazes.py` shows that on mazes that Grid9 does not have: the two walls of L1 and L2, in columns 3
and 5, with their doors in other rows than 1 and 7. A task is a start and a goal among the free cells of a maze, with
Grid9's budget of 25 moves, which is enough for every task drawn here. Tasks solved by the audited models, of 200
per maze:

| Maze | L1, within a room | L1, through a door | L2, within a room | L2, through a door |
| --- | --- | --- | --- | --- |
| As trained, doors in rows 1 and 7 | 66 of 66 | 134 of 134 | 66 of 66 | 134 of 134 |
| One door moved, to rows 3 and 7 | 66 of 66 | 24 of 134 | 66 of 66 | 25 of 134 |
| Both doors moved, to rows 7 and 1 | 65 of 65 | 1 of 135 | 65 of 65 | 1 of 135 |

With one door moved, the agent solves the 24 tasks that need only the door that stayed, and 0 and 1 of the other 110.
With both doors moved, it solves 1 of the 135 tasks that lead through a door. It heads for where the door was: 12.8
of its 25 moves run into a wall. Within a room, where no door is needed, it solves every task.

The frames show the new doors, and the latent states do not. A detector scores each patch by what the patch looks
like, without knowing where it is, and reports the mean position of the patches that it marks. All wall patches look
alike, so of the walls only their mean position gets through, and that depends on the sum of the door rows alone.
On frames of L1 with doors in rows 7 and 1, or in rows 3 and 5, every position of the agent gives the latent state
that it gives in the trained maze: to a millionth of a step of the agent, with the audited weights and with random
ones (`tests/test_mazes.py`). Other sums move the latent states, by 0.12 of a step for doors in rows 1 and 3. So this
comes with the encoder, whatever it is trained on. The model has no way to notice that the doors moved, and plans
with the maze that it knows.

More data cannot fix that. Trained on 1,000 episodes that each have one of 60 mazes (60 of the 81 pairs of door rows),
with the settings of the audited models, the method finds 81 states where those mazes have 3,900: the agent's cell,
and nothing of the maze. In the mazes that it was shown, it solves all 82 tasks within a room, and 8 of the 118 that
lead through a door, of which 116 can be solved. In the 21 mazes that it was not shown, it solves all 83, and 17 of
117. That is one training run, with seed 0.

To read a maze, a model has to keep where the walls are, not only their mean. The audited method has nothing for
that. The next section adds it.

The counts are in [results/mazes.md](results/mazes.md).

## Reading a maze from the frame

> [!NOTE]
> This came after the audit. It changes none of the audited models and none of the numbers above. Its mazes are not
> among Grid9's tasks, so nothing here is part of the bar.

<p align="center">
  <img src="assets/maze.gif" width="720" alt="Animation of one task in a maze with doors in rows 3 and 7, which neither model was shown in training. The model without a map goes to the wall and walks into it 18 times in its 25 moves. The model with a map goes through the door and reaches the goal in 8 moves.">
</p>

<p align="center"><sub>One task, as an example: the first one through a door in the list of the 21 mazes that neither
model was shown. The counts follow.</sub></p>

The encoder cannot show a maze, so the predictor gets a second look at the frame (`maps.py`). The model is the one
trained on 60 mazes above, with three additions:

1. **A map of the frame** (`model.Map`). A small network describes each patch of 8x8 pixels by 4 learned numbers, and
   they stay where the patch is. Nothing is pooled over the frame, so two walls that look alike stay two walls.
2. **A look around the agent** (`model.look`, `train.keypoints`). The predictor is shown the map at the agent's patch
   and at the 8 patches around it. It reads where the agent is off the latent state: least squares gives the position
   of each detector back from the latent states of the training frames, and a detector that comes back to a tenth of a
   patch, and that moves, is a keypoint. This model has one. It is where the agent is, to a ten-thousandth of a patch
   in every cell of the 60 mazes (`tests/test_maps.py`). So what the predictor learns about a wall next to the agent
   holds wherever the agent is.
3. **A map for each task** (`policy.Run`). A task plans on a graph of its own, with the map of its first frame.

The encoder and the latent states stay as they are: 81 states, the agent's cell. Only the predictor is fitted again,
on the same 1,000 episodes, and the map learns with it, from the predictor's loss alone (`train.refine`). No loss
names a wall or a door. Each window of training is shown the map of another frame of its episode, so the map is only
of use for what stays in its place.

### How it was tested

- **Mazes never shown.** Of the 81 pairs of door rows, 60 are in the training episodes and 21 are not. The 21 are new
  pairs, not new rows: each row was shown for either door, with other rows of the other door.
- **Mazes of other shapes.** Three kinds whose walls are where no model was shown a wall, with doors anywhere in them:
  walls in columns 2 and 6, walls in rows 3 and 5, and one wall, in column 4 (`maps.SHAPES`).
- **A test apart from the development.** The model with a map was developed on 45 of the 60 mazes, with the other 15
  set aside (`maps --dev`). The 21 mazes were set apart before that, and the three shapes were fixed in the code
  before the model with a map had played anywhere but in the mazes of its development. All were played once, at the
  end, with the model of training seed 0. That two more training seeds would follow was decided before that run too.
- **A reference that learns nothing.** A table of the same 60,000 training frames plays the same tasks, with the
  planner's dynamic programming (`table.Table`), as in the audit.
- **The tasks of the section above.** 200 per row, with Grid9's budget of 25 moves. The model without a map is
  `runs/mazes-0.pt`, played again from its file: it solves as many tasks as `results/mazes.md` says.

In the development, showing the predictor the whole map from the middle of the frame changed nothing: in the 15 mazes
set aside it solved 6 of 116 tasks through a door, as many as without a map. Shown around the agent, the map solved
all 116, without a move into a wall. Its two settings, 4 numbers for a patch and one patch to each side, are the first
values that were tried, and everything else is set as for the audited models.

### What it solves

<p align="center">
  <a href="assets/mazes.png"><img src="assets/mazes.png" width="720" alt="Bar chart of the tasks solved that lead through a door, by ETA-JEPA trained on 60 mazes, by the same model with a map of the frame in three training runs, and by a table of its training frames. In the 60 mazes shown in training: 7% without a map, 98% with one, and 48% for the table, where 98% is possible. In 21 mazes never shown: 15% without a map, 100% with one, and 3% for the table, where 100% is possible. With walls in columns 2 and 6: 11% without a map, 95%, 98% and 99% with one, and 2% for the table, where 99% is possible. With walls in rows 3 and 5: 5% without a map, 62%, 58% and 13% with one, and 0% for the table, where 100% is possible. With one wall, in column 4: 8% without a map, 100%, 100% and 14% with one, and 1% for the table, where 100% is possible."></a>
</p>

Tasks solved of those that lead through a door. Each row has 200 tasks, and the others stay within a room. The last
three rows are the mazes of other shapes. The model with a map is given for each of its three training runs. The other
columns, and the chart's blue bars, are for seed 0, the run that was played first:

| Tasks through a door in | Tasks | Without a map | With a map, seeds 0, 1 and 2 | Table of the training frames | Best possible |
| --- | ---: | ---: | --- | ---: | ---: |
| 60 mazes shown in training | 118 | 8 | **116, 116, 116** | 57 | 116 |
| 21 mazes never shown | 117 | 17 | **117, 117, 117** | 3 | 117 |
| Walls in columns 2 and 6 | 129 | 14 | **122, 127, 128** | 3 | 128 |
| Walls in rows 3 and 5 | 135 | 7 | **84, 78, 17** | 0 | 135 |
| One wall, in column 4 | 98 | 8 | **98, 98, 14** | 1 | 98 |

Without a map, the runs of seeds 1 and 2 solve no more than 14 in any row.

- **Doors that moved.** With a map, each run solves every task that can be solved, in the mazes that it was shown and
  in the 21 that it was not: 116 of 118 and 117 of 117, where the run of seed 0 solved 8 and 17 without. It no longer
  heads for a door that is not there: 0.1 and 0.0 of its moves per task run into a wall, against 17.5 and 16.1.
- **A table of the frames does not get there.** In the mazes that it was shown, it knows the first frame and the goal
  of 113 of the 118 tasks. But 1,000 episodes are 17 per maze, and their moves lead from one to the other in time for
  55 of them (`tests/test_maps.py`): it solves 57. Of a maze that it was not shown it knows no frame, and moves at
  random: 3 of 117, and 22 of 83 within a room.
- **Walls in other columns.** 122, 127 and 128 of 129, of which 128 can be solved. Within a room, the run of seed 0
  solves 62 of 71, fewer than the 66 of its model without a map, and the other two all 71.
- **Walls that lie across.** 84, 78 and 17 of 135. The runs of seeds 0 and 1 walk into a wall 4.7 and 5.0 times per
  task.
- **One wall.** Two runs solve all 98 tasks, and all 102 within a room. The run of seed 2 solves 14, and 53 of 102
  within a room.
- **In that run, the encoder loses the agent.** This was looked at after the test (`maps --states`). In the mazes of
  the training, an encoder gives each cell of the agent one latent state, whatever the maze, and the planner's graph
  starts from those 81 states. Around one wall, the encoder of seed 2 puts the first frame of 169 of the 200 tasks
  further from the state of its cell than the planner allows for one state, and around walls that lie across, 179. For
  the planner, the agent is then somewhere else, or nowhere that it knows. The encoders of seeds 0 and 1 do that to no
  first frame around one wall, and to 9 and 27 of 200 around walls that lie across, so part of what those runs miss
  there may be the encoder's doing too. Doors in other rows and walls in other columns move no latent state that far,
  in any run. With a map, the model of seed 2 looks around two keypoints where the other two look around one. But its
  model without a map is lost in the same mazes: within a room it solves 43 of 102 and 48 of 65 tasks, where the other
  two runs solve all 102, and 62 and 60 of 65. So this failure comes before the map. Where the walls are can move what
  the encoder says about the agent, and training on 60 mazes of one shape left that to chance.

All counts, the moves into a wall and the development are in [results/maps.md](results/maps.md).

### Limits of this test

- **New pairs, not new doors.** In the 21 mazes, every door is in a row where the training showed a door. Only the
  pair is new. Doors elsewhere are tested by the other shapes alone.
- **Other shapes only in part, and not in every run.** No run solves more than 84 of the 135 tasks through a door
  around walls that lie across, and one run of three loses the agent around walls that it was not trained on. Three
  runs do not say how often that happens. Whether the other two misread walls that lie across, or lose their place
  next to them, was not looked into. Nothing was changed after the test: what is changed after a look at these mazes
  can no longer be tested on them.
- **A third part was not built.** A task that sees a move fail does not correct its graph, so an agent that misreads a
  wall walks into it again. In the development no move failed with the map, so there was nothing to build that on. It
  would need new mazes to develop on, and new ones to test on. It would not help an agent whose encoder has lost it.
- **How much of this is learning.** A table of whole frames cannot know a maze that it was not shown, so it is a weak
  reference here. What the map adds is a local rule: a move fails when the patch that it leads to shows a wall. A
  table of the patches around the agent could hold that rule too, once something says where the agent is. No such
  table was built.
- **L1's kind of frame only.** Nothing moves in these frames but the agent: no distractor and no flicker as in L2, no
  block as in L3. The map is that of a task's first frame, so a maze that changed during a task would be planned with
  the old map.
- **Mazes of our own making.** They are drawn by `mazes.py`, not by a benchmark. wmaudit has no adapter for them, and
  no other model has played them.

## What this does not show

- Anything about mazes in general. The audited models know one maze by heart, and the encoder cannot show them
  another. With a map, a model finds doors that moved. In mazes of other shapes it finds part of the doors, and in one
  training run of three its encoder loses the agent in two of the three shapes. All of these are 9x9 mazes of L1's
  kind, with straight walls (see above).
- Seven of the ten benchmarks do not need a world model: memory and planning reach their ceiling (see above). What
  was learned is tested by L2 and by a few dozen tasks of L3.
- Grid9 is a small world: at most 6,480 states, drawn without noise except in L2. The encoder's keypoints and the
  planner's graph suit it. A world with continuous states has no distinct latent states to make nodes of.
- The inverse model keeps what the actions move, and nothing else. A goal that is about something else, such as where
  the distractor of L2 is, could not be told from any other goal.
- The predictor is not faithful everywhere. In L5 it invents 41 states next to the 81 of the training data, gives
  1.7% of its probability to outcomes that never happened, and none to 0.15% of the recorded steps. In L3 the training
  data shows 4,581 of the 6,480 states. One move from them the predictor imagines 682 more, and nothing checks what it
  imagines beyond, until a task's frame shows it. Neither costs a task here.
- In L5 the best possible policy is told the hidden wind. The agent neither sees it nor works it out from the gusts
  of an episode: it plans as if every gust came from a direction drawn afresh. The budget of 25 steps leaves room for
  that.
- Each level has its own model, trained on that level's data, with the same settings. The only other worlds tried
  are the mazes above.
- The audit is of one training run per level. Training on Apple's GPU is not reproducible bit for bit, so a rerun
  gives other weights. The `Encoder` works around a bug there: the gradient of a linear layer is wrong once it is
  applied to more than 32,768 rows (torch 2.9.1).

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest                             # Three to six minutes.
.venv/bin/python -m etajepa.evaluate                   # Writes results/audit.md again from the counts in results/parts.
.venv/bin/python -m etajepa.ablate                     # Writes results/ablations.md again from results/ablations.json.
.venv/bin/python -m etajepa.mazes                      # The audited models in other mazes: ten seconds.
.venv/bin/python -m etajepa.maps                       # The models of 60 mazes, without and with a map: two minutes.
.venv/bin/python -m etajepa.mazes --train              # Trains the method on 60 mazes again: see the warning below.
.venv/bin/python -m etajepa.train l0 --name new-l0     # And l1 to l5. Four to eight minutes each on an Apple M2.
.venv/bin/python -m etajepa.diagnose l0 --name new-l0  # Against the true states, and on tasks of development seeds.
.venv/bin/python -m etajepa.evaluate --prefix new- --out results-new  # The audit of those models: 40 minutes.
```

> [!WARNING]
> Three commands train again and write over models that this page reports on, and training on Apple's GPU does not
> give the same weights twice: `train` without `--name` (the audited `runs/l0.pt`), `mazes --train`
> (`runs/mazes-0.pt`, and `results/mazes.*` with it) and `maps --fit` (`runs/maps-0.pt`, and `results/maps.*` with
> it). `git checkout runs results` brings back what was reported.

`evaluate` and `ablate` play only what their files of counts lack: to play a variant again, take it out of
`results/ablations.json`. Playing them all takes about two and a half hours. The first run of a level rebuilds its
training frames with CleanJepa's generator and seeds: a minute, and 5 to 41 MB a level in `~/.cache/etajepa`.

`maps` plays the two models of 60 mazes as they are in `runs/`, and writes `results/maps.*` again: played again on
the Mac of the audit, they gave the same counts. It only reads `runs/mazes-0.pt`, and it stops if `runs/maps-0.pt`
was fitted to another model. `maps --more 1 2` trains both models again from other seeds (eleven minutes each),
`maps --dev 0` repeats the development, and `maps --states 0` measures what the walls of the tasks do to the
latent states. The models that `--more` and `--dev` write, and those of `train --name`, stay in `runs/`, where Git
ignores them.

The figures of this page are drawn by the scripts in `assets/`, from `results/` and `runs/`. They need matplotlib:
`.venv/bin/pip install -e ".[figures]"`.

The installation brings [wmaudit](https://github.com/plouis01/wmaudit) 0.4.0, and with it CleanJepa. The version of
wmaudit is pinned, because an audit belongs to one version: `evaluate.py` holds what wmaudit's policies solve against
wmaudit's own reports, as its repository has them at that version (`reference/`), and refuses counts that another
version played. A later wmaudit may bring policies that these files lack, as 0.3.0 brought the lookup that plans.

The audit first ran on 15 December 2026 with wmaudit 0.2.0, and again on 17 December with wmaudit 0.4.0: the same
models, tasks and seeds. `results/` has the second run. In it, the agent, the table and every policy of the first run
solved the same tasks as before, one for one, and wmaudit's two lookups that plan are new. The first run's report is
[in the history](https://github.com/plouis01/ETA-JEPA/blob/cdf0d8297d5927139f4f511b671effad080b79a4/results/audit.md).

Both runs used Python 3.14.0, torch 2.9.1, numpy 2.4.1 and CleanJepa 0.5.1, on the Apple M2 that trained the models
on its GPU. A new installation gets the newest CleanJepa, which was 1.1.0 on 17 December 2026. With that one, the
audited models score the same: on each of the ten benchmarks, CleanJepa's 50 published tasks and the first 50 tasks
of the audit were played again, and those of the audit came out the same task by task.

## Files

- `etajepa/model.py`: the encoder, the predictor, the inverse model and the losses.
- `etajepa/train.py`: training, the scaling of the latent space, and the fit of the predictor.
- `etajepa/plan.py`: the graph of latent states, and dynamic programming on it.
- `etajepa/policy.py`: the agent, as a policy for wmaudit and for CleanJepa's own loop.
- `etajepa/table.py`: the table of the training frames, the reference that learns nothing.
- `etajepa/evaluate.py`, `ablate.py`, `diagnose.py` and `mazes.py`: the audit, the variants, checks against the true
  states, and the other mazes.
- `etajepa/maps.py`: the model with a map of the frame, in mazes that it was not shown.
- `runs/`: the six trained models of the audit, 1.4 to 1.7 MB each, and the two models of 60 mazes: `mazes-0.pt`
  without a map, and `maps-0.pt` with one. Training again gives other weights.
- `results/`: the audit's report and counts, task by task, the variants' counts, and those of the mazes: `mazes.*`
  for the models without a map, `maps.*` for the one with a map.
- `assets/`: the figures of this page, and the scripts that draw them.
- `reference/`: copies of three files of wmaudit's repository at its version 0.4.0. Two are its own audits of Grid9,
  with the seeds of this audit. The third has the scores that CleanJepa published on 6 December 2026.
- `tests/`: each part on inputs whose answer is known, the planner and the table against wmaudit's exact solver, a
  small model trained end to end, what the encoder cannot show of a maze, what a map shows of one, and that the
  audit's report is what its stored counts give.

MIT licence: see [LICENSE](LICENSE).
