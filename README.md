# ETA-JEPA: Grid9 from frames, up to the best possible score

A JEPA world model and a planner for the six Grid9 worlds of [CleanJepa](https://github.com/HappyFox001/CleanJepa). It
learns from the frames and actions of each level's published training data: no rewards, no states, no decoder.
[wmaudit](https://github.com/plouis01/wmaudit) then scores it on 1,000 fresh tasks per benchmark, next to its policies
that learn nothing and to the best possible policy.

It was built after a post on X of 13 December 2026 that called JEPA solved, and after
[open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa), an unofficial reconstruction, which reports 57.5% on
40 LIBERO tasks with 10 demonstrations per task, and 51.7% with 20. It tests neither. It asks a smaller question, where
solved has an exact meaning: Grid9's worlds are small enough to compute the best possible score, so there is a ceiling
to reach, and wmaudit measures how much of a score memory alone explains. That is the only sense in which anything is
solved here. It says nothing about robots, LIBERO or large models.

In short:

- On all ten benchmarks, the agent solves as many tasks as the best possible policy: every task that can be solved, up
  to the luck of the slips in L4.
- Most of that is not learning. A table of the training frames, planned on in the same way, does as well on seven of
  the ten. The world model is needed where no frame repeats (L2, with nearby and with distant goals) and for the states
  of L3 that the training data lacks.
- Training is a lottery on L2: 3 of 10 initialisations never find the agent. The training loss shows it, so `train.py`
  now starts such a run over. The audited models are first attempts with seed 0.
- It cannot read a maze. Of the walls, the encoder passes on only their mean position, so doors in rows 1 and 7 look
  the same to it as doors in rows 7 and 1. With both doors moved, the audited models solve every task within a room
  and 1 of the 135 that lead through a door. Trained on 60 mazes, the method solves 8 of 118. More data cannot fix
  that.
- The idea is not new. AC-State ([Lamb et al., 2022](https://arxiv.org/abs/2207.08229)) already trained an encoder
  with a multi-step inverse model and planned on a graph of the states that it found.

## Result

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

The lookups of wmaudit 0.2.0 copy recorded pieces of episodes, one action at a time. A table of the training frames
remembers more (`table.Table`): every distinct frame is a state, the recorded moves say where each move led from it
and how often, and the agent's dynamic programming picks the moves. It learns nothing and has no encoder. It was added
after the audit, as a reference, and is not part of the bar.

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
places states that it has never seen. The rest is memory and planning. It also means that the lookups of wmaudit
0.2.0 underestimate what memory can do in worlds this small: counted as a lookup, the table raises wmaudit's lookup
flag on grid9-l1-far and grid9-l4-far, where wmaudit's own lookups solve a third of the tasks at most.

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

How the numbers were kept honest:

- The model trains on frames and actions. The true states are used in `diagnose.py`, in the tests and in the
  diagnostics quoted below, to check what a model learned, and nowhere in training or planning.
- Everything was developed on tasks of other seeds (`diagnose.DEV_SEEDS`). The tasks of the audit were played once,
  with the models in `runs/`, which have not been trained again since.
- Every training run up to the audit used seed 0, the default. No seed was picked.
- One method and one set of settings for all six levels, and one model per level, as in CleanJepa's own results.
- No task learns from another: each plans on its own copy of the agent's graph (`policy.Run`).
- wmaudit's policies are run again on the same tasks, and solve exactly as many as in wmaudit's own reports of Grid9
  (`reference/wmaudit-grid9*.json`).
- Four things came after the audit, and none changes the audited models or their moves: the table of the training
  frames, which then played the audit's tasks once; the rule that starts a failed training run over (see below); the
  variants below, on development tasks; and the other mazes below, which are not among Grid9's tasks.

## How it works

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

An encoder that could show a maze would have to keep where the walls are, not only their mean. That is another
encoder, and it was not tried.

The counts are in [results/mazes.md](results/mazes.md).

## What this does not show

- Anything about mazes in general. The models know one maze by heart, and the encoder cannot show them another (see
  above).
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
.venv/bin/python -m pytest                             # Two to three minutes.
.venv/bin/python -m etajepa.evaluate                   # Writes results/audit.md again from the counts in results/parts.
.venv/bin/python -m etajepa.ablate                     # Writes results/ablations.md again from results/ablations.json.
.venv/bin/python -m etajepa.mazes                      # The audited models in other mazes: ten seconds.
.venv/bin/python -m etajepa.mazes --train              # And the method trained on 60 mazes: three minutes.
.venv/bin/python -m etajepa.train l0 --name new-l0     # And l1 to l5. Four to eight minutes each on an Apple M2.
.venv/bin/python -m etajepa.diagnose l0 --name new-l0  # Against the true states, and on tasks of development seeds.
.venv/bin/python -m etajepa.evaluate --prefix new- --out results-new  # The audit of those models: two hours.
```

Without `--name`, `train` writes `runs/l0.pt` over the audited model. `evaluate` and `ablate` play only what their
files of counts lack: to play a variant again, take it out of `results/ablations.json`. Playing them all takes
about two and a half hours. `mazes --train` keeps its model in `runs/mazes-0.pt`, which Git ignores, like the models
that `train --name` writes. The first run of a level rebuilds its training frames with CleanJepa's generator and
seeds: a minute, and 5 to 41 MB a level in `~/.cache/etajepa`.

The installation brings [wmaudit](https://github.com/plouis01/wmaudit) 0.2.0, and with it CleanJepa. The version of
wmaudit is pinned: `evaluate.py` adds the table of the training frames to wmaudit's report as a policy of its own,
`lookup (table)`, and a wmaudit that has a baseline of that name would show it twice or write over it.

The audit ran with Python 3.14.0, torch 2.9.1, numpy 2.4.1 and CleanJepa 0.5.1, on an Apple M2 and its GPU. A new
installation gets the newest CleanJepa, which was 1.1.0 on 15 December 2026. With that one, the audited models score
the same: on each of the ten benchmarks, CleanJepa's 50 published tasks and the first 50 tasks of the audit were
played again, and those of the audit came out the same task by task.

## Files

- `etajepa/model.py`: the encoder, the predictor, the inverse model and the losses.
- `etajepa/train.py`: training, the scaling of the latent space, and the fit of the predictor.
- `etajepa/plan.py`: the graph of latent states, and dynamic programming on it.
- `etajepa/policy.py`: the agent, as a policy for wmaudit and for CleanJepa's own loop.
- `etajepa/table.py`: the table of the training frames, the reference that learns nothing.
- `etajepa/evaluate.py`, `ablate.py`, `diagnose.py` and `mazes.py`: the audit, the variants, checks against the true
  states, and the other mazes.
- `runs/`: the six trained models of the audit, 1.4 to 1.7 MB each. Training again gives other weights.
- `results/`: the audit's report and counts, task by task, the variants' counts, and those of the mazes.
- `reference/`: copies of three files of wmaudit's repository at its version 0.2.0. Two are its own audits of Grid9,
  with the seeds of this audit. The third has the scores that CleanJepa published on 6 December 2026.
- `tests/`: each part on inputs whose answer is known, the planner and the table against wmaudit's exact solver, a
  small model trained end to end, and what the encoder cannot show of a maze.

MIT licence: see [LICENSE](LICENSE).
