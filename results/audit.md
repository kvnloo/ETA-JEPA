# ETA-JEPA on Grid9

20 draws of 50 fresh tasks for each benchmark, with wmaudit's seeds. Played with wmaudit 0.4.0.

The bar is cleared on 8 of 10 benchmarks.

| Benchmark | ETA-JEPA | 95% interval | Lookup (pixels) | Best possible | Above the lookup (tasks that only one of the two solves) | Within 2 points of the best | Table of the training frames | Tasks that only the agent solves, to those that only the table solves |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| grid9-l0 | 100.0% | 99.6 to 100.0 | 100.0% | 100.0% | the lookup is at the ceiling | yes: 0.0 points below | 100.0% | 0 to 0 |
| grid9-l1 | 100.0% | 99.6 to 100.0 | 99.6% | 100.0% | no: 4 to 0, p = 0.25 | yes: 0.0 points below | 100.0% | 0 to 0 |
| grid9-l2 | 100.0% | 99.6 to 100.0 | 24.1% | 100.0% | yes: 759 to 0, p < 0.001 | yes: 0.0 points below | 18.8% | 812 to 0 |
| grid9-l3 | 100.0% | 99.6 to 100.0 | 68.7% | 100.0% | yes: 313 to 0, p < 0.001 | yes: 0.0 points below | 97.7% | 23 to 0 |
| grid9-l4 | 99.9% | 99.4 to 100.0 | 90.2% | 99.9% | yes: 98 to 1, p < 0.001 | yes: 0.0 points below | 100.0% | 0 to 1 |
| grid9-l5 | 100.0% | 99.6 to 100.0 | 99.9% | 100.0% | no: 1 to 0, p = 1 | yes: 0.0 points below | 100.0% | 0 to 0 |
| grid9-l0-far | 100.0% | 99.6 to 100.0 | 18.5% | 100.0% | yes: 815 to 0, p < 0.001 | yes: 0.0 points below | 100.0% | 0 to 0 |
| grid9-l1-far | 97.5% | 96.3 to 98.3 | 10.1% | 97.5% | yes: 874 to 0, p < 0.001 | yes: 0.0 points below | 97.5% | 0 to 0 |
| grid9-l2-far | 97.5% | 96.3 to 98.3 | 0.0% | 97.5% | yes: 975 to 0, p < 0.001 | yes: 0.0 points below | 0.0% | 975 to 0 |
| grid9-l4-far | 98.5% | 97.5 to 99.1 | 19.0% | 97.8% | yes: 797 to 2, p < 0.001 | yes: 0.7 points above | 97.6% | 21 to 12 |

On grid9-l1 and grid9-l5, the lookup is itself within 2 points of the best possible policy, so few tasks are left on which an agent could do better than it, too few for the first test. The bar was written before the first run and stands as written: there it asked for more than the tasks can show.

The table of the training frames is not part of the bar. It learns nothing: the distinct training frames are its states, the moves recorded between them its model, and it plans on them as the agent plans on its graph (`table.Table`). Where it solves as much as the agent, memory with planning explains the score, and the world model had nothing to add.

wmaudit's own policies solved exactly as many tasks as in its reports (`reference/wmaudit-grid9*.json`).

On the 50 tasks of CleanJepa's published results (seed 0), through CleanJepa's own loop:

| Benchmark | ETA-JEPA | Best published model |
| --- | --- | --- |
| grid9-l0 | 50 of 50 | 44 of 50 (DINO-WM) |
| grid9-l1 | 50 of 50 | 36 of 50 (INTACT (CEM)) |
| grid9-l2 | 50 of 50 | 31 of 50 (DINO-WM) |
| grid9-l3 | 50 of 50 | 28 of 50 (INTACT (CEM)) |
| grid9-l4 | 50 of 50 | 43 of 50 (LpWM, INTACT (direct)) |
| grid9-l5 | 50 of 50 | 50 of 50 (INTACT (direct)) |
| grid9-l0-far | 50 of 50 | none published |
| grid9-l1-far | 50 of 50 | none published |
| grid9-l2-far | 50 of 50 | none published |
| grid9-l4-far | 47 of 50 | none published |

## wmaudit's report

The policies in this report are wmaudit's own. Since its version 0.3.0 they include `lookup with planning`, which plans on the recorded moves, like the table of the training frames above (`table.Table`). So the table is not listed again. With the images, the two solve the same tasks on 7 of 10 benchmarks. Tasks that only wmaudit's lookup solves, to those that only the table solves: 145 to 147 on grid9-l2, 3 to 2 on grid9-l3 and 2 to 4 on grid9-l4-far. On grid9-l1-far, grid9-l2-far and grid9-l4-far, wmaudit's lookup flag is raised only by its lookups that plan.

Share of tasks solved by policies that learn nothing:

| Benchmark | Do nothing | Random actions | Lookup (state) | Lookup (pixels) | Lookup with planning (state) | Lookup with planning (pixels) | Best possible | Solution in training data | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| grid9-l0 | 0.0% | 12.3% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 99.8% | floor, lookup, recorded solutions, number of tasks |
| grid9-l1 | 0.0% | 18.6% | 100.0% | 99.6% | 100.0% | 100.0% | 100.0% | 99.5% | floor, lookup, recorded solutions, number of tasks |
| grid9-l2 | 0.0% | 18.6% | 100.0% | 24.1% | 100.0% | 18.6% | 100.0% | 99.9% | floor, lookup, recorded solutions, number of tasks |
| grid9-l3 | 0.0% | 5.1% | 88.0% | 68.7% | 99.8% | 97.8% | 100.0% | 61.3% | lookup, recorded solutions, number of tasks |
| grid9-l4 | 0.0% | 9.6% | 90.6% | 90.2% | 100.0% | 100.0% | 99.9% | 99.8% | floor, lookup, recorded solutions, number of tasks |
| grid9-l5 | 9.3% | 28.7% | 99.9% | 99.9% | 100.0% | 100.0% | 100.0% | 100.0% | floor, lookup, recorded solutions, number of tasks |
| grid9-l0-far | 0.0% | 0.0% | 99.7% | 18.5% | 100.0% | 100.0% | 100.0% | 2.7% | lookup, number of tasks |
| grid9-l1-far | 0.0% | 0.0% | 31.3% | 10.1% | 97.5% | 97.5% | 97.5% | 3.8% | lookup, ceiling, number of tasks |
| grid9-l2-far | 0.0% | 0.0% | 31.9% | 0.0% | 97.5% | 0.0% | 97.5% | 0.0% | lookup, ceiling, number of tasks |
| grid9-l4-far | 0.0% | 0.0% | 33.4% | 19.0% | 97.4% | 97.4% | 97.8% | 21.4% | lookup, recorded solutions, ceiling, number of tasks |

How the 10 published model scores compare with them. Better and worse mean p < 0.05 in McNemar's exact test, which compares them task by task on the same tasks, after Holm's correction for 10 comparisons:

|  | Model better | Unclear | Model worse |
| --- | ---: | ---: | ---: |
| Against random actions | 10 | 0 | 0 |
| Against lookup (state) | 5 | 5 | 0 |
| Against lookup (pixels) | 7 | 3 | 0 |
| Against lookup with planning (state) | 0 | 10 | 0 |
| Against lookup with planning (pixels) | 3 | 7 | 0 |

### grid9-l0

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 12.3% | 10.4 to 14.5 |
| Lookup (state) | 100.0% | 99.6 to 100.0 |
| Lookup (pixels) | 100.0% | 99.6 to 100.0 |
| Lookup with planning (state) | 100.0% | 99.6 to 100.0 |
| Lookup with planning (pixels) | 100.0% | 99.6 to 100.0 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 12.3%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state), 100.0% (pixels). Planning on the recorded moves solves 100.0% (state), 100.0% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 99.8% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

Published model scores, on the 1000 tasks of this audit (seeds 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000 and 20000), compared task by task:

| Model | Solved | Against random actions, 12.3% | Against lookup (state), 100.0% | Against lookup (pixels), 100.0% | Against lookup with planning (state), 100.0% | Against lookup with planning (pixels), 100.0% |
| --- | ---: | --- | --- | --- | --- | --- |
| ETA-JEPA | 100% | +88 points, better (p < 0.001) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) |

### grid9-l1

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 18.6% | 16.3 to 21.1 |
| Lookup (state) | 100.0% | 99.6 to 100.0 |
| Lookup (pixels) | 99.6% | 99.0 to 99.8 |
| Lookup with planning (state) | 100.0% | 99.6 to 100.0 |
| Lookup with planning (pixels) | 100.0% | 99.6 to 100.0 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 18.6%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state), 99.6% (pixels). Planning on the recorded moves solves 100.0% (state), 100.0% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 99.5% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

Published model scores, on the 1000 tasks of this audit (seeds 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000 and 20000), compared task by task:

| Model | Solved | Against random actions, 18.6% | Against lookup (state), 100.0% | Against lookup (pixels), 99.6% | Against lookup with planning (state), 100.0% | Against lookup with planning (pixels), 100.0% |
| --- | ---: | --- | --- | --- | --- | --- |
| ETA-JEPA | 100% | +81 points, better (p < 0.001) | +0 points, unclear (p = 1) | +0 points, unclear (p = 0.38) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) |

### grid9-l2

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 18.6% | 16.3 to 21.1 |
| Lookup (state) | 100.0% | 99.6 to 100.0 |
| Lookup (pixels) | 24.1% | 21.6 to 26.8 |
| Lookup with planning (state) | 100.0% | 99.6 to 100.0 |
| Lookup with planning (pixels) | 18.6% | 16.3 to 21.1 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 18.6%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state), 24.1% (pixels). Planning on the recorded moves solves 100.0% (state), 18.6% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 99.9% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

Published model scores, on the 1000 tasks of this audit (seeds 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000 and 20000), compared task by task:

| Model | Solved | Against random actions, 18.6% | Against lookup (state), 100.0% | Against lookup (pixels), 24.1% | Against lookup with planning (state), 100.0% | Against lookup with planning (pixels), 18.6% |
| --- | ---: | --- | --- | --- | --- | --- |
| ETA-JEPA | 100% | +81 points, better (p < 0.001) | +0 points, unclear (p = 1) | +76 points, better (p < 0.001) | +0 points, unclear (p = 1) | +81 points, better (p < 0.001) |

### grid9-l3

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 5.1% | 3.9 to 6.6 |
| Lookup (state) | 88.0% | 85.8 to 89.9 |
| Lookup (pixels) | 68.7% | 65.8 to 71.5 |
| Lookup with planning (state) | 99.8% | 99.3 to 99.9 |
| Lookup with planning (pixels) | 97.8% | 96.7 to 98.5 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 5.1%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 88.0% (state), 68.7% (pixels). Planning on the recorded moves solves 99.8% (state), 97.8% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 61.3% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

Published model scores, on the 1000 tasks of this audit (seeds 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000 and 20000), compared task by task:

| Model | Solved | Against random actions, 5.1% | Against lookup (state), 88.0% | Against lookup (pixels), 68.7% | Against lookup with planning (state), 99.8% | Against lookup with planning (pixels), 97.8% |
| --- | ---: | --- | --- | --- | --- | --- |
| ETA-JEPA | 100% | +95 points, better (p < 0.001) | +12 points, better (p < 0.001) | +31 points, better (p < 0.001) | +0 points, unclear (p = 1) | +2 points, better (p < 0.001) |

### grid9-l4

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 9.6% | 7.9 to 11.6 |
| Lookup (state) | 90.6% | 88.6 to 92.3 |
| Lookup (pixels) | 90.2% | 88.2 to 91.9 |
| Lookup with planning (state) | 100.0% | 99.6 to 100.0 |
| Lookup with planning (pixels) | 100.0% | 99.6 to 100.0 |
| Best possible | 99.9% | 99.4 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 9.6%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 90.6% (state), 90.2% (pixels). Planning on the recorded moves solves 100.0% (state), 100.0% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 99.8% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | ok | The best known policy solves 99.9%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

Published model scores, on the 1000 tasks of this audit (seeds 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000 and 20000), compared task by task:

| Model | Solved | Against random actions, 9.6% | Against lookup (state), 90.6% | Against lookup (pixels), 90.2% | Against lookup with planning (state), 100.0% | Against lookup with planning (pixels), 100.0% |
| --- | ---: | --- | --- | --- | --- | --- |
| ETA-JEPA | 100% | +90 points, better (p < 0.001) | +9 points, better (p < 0.001) | +10 points, better (p < 0.001) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) |

### grid9-l5

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 9.3% | 7.7 to 11.3 |
| Random actions | 28.7% | 26.0 to 31.6 |
| Lookup (state) | 99.9% | 99.4 to 100.0 |
| Lookup (pixels) | 99.9% | 99.4 to 100.0 |
| Lookup with planning (state) | 100.0% | 99.6 to 100.0 |
| Lookup with planning (pixels) | 100.0% | 99.6 to 100.0 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 28.7%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 99.9% (state), 99.9% (pixels). Planning on the recorded moves solves 100.0% (state), 100.0% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

Published model scores, on the 1000 tasks of this audit (seeds 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000 and 20000), compared task by task:

| Model | Solved | Against random actions, 28.7% | Against lookup (state), 99.9% | Against lookup (pixels), 99.9% | Against lookup with planning (state), 100.0% | Against lookup with planning (pixels), 100.0% |
| --- | ---: | --- | --- | --- | --- | --- |
| ETA-JEPA | 100% | +71 points, better (p < 0.001) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) |

### grid9-l0-far

20 runs of 50 tasks, budget of 16 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 0.0% | 0.0 to 0.4 |
| Lookup (state) | 99.7% | 99.1 to 99.9 |
| Lookup (pixels) | 18.5% | 16.2 to 21.0 |
| Lookup with planning (state) | 100.0% | 99.6 to 100.0 |
| Lookup with planning (pixels) | 100.0% | 99.6 to 100.0 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 0.0%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 99.7% (state), 18.5% (pixels). Planning on the recorded moves solves 100.0% (state), 100.0% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | ok | The training data contains a solution to 2.7% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

Published model scores, on the 1000 tasks of this audit (seeds 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000 and 20000), compared task by task:

| Model | Solved | Against random actions, 0.0% | Against lookup (state), 99.7% | Against lookup (pixels), 18.5% | Against lookup with planning (state), 100.0% | Against lookup with planning (pixels), 100.0% |
| --- | ---: | --- | --- | --- | --- | --- |
| ETA-JEPA | 100% | +100 points, better (p < 0.001) | +0 points, unclear (p = 1) | +82 points, better (p < 0.001) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) |

### grid9-l1-far

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 0.0% | 0.0 to 0.4 |
| Lookup (state) | 31.3% | 28.5 to 34.2 |
| Lookup (pixels) | 10.1% | 8.4 to 12.1 |
| Lookup with planning (state) | 97.5% | 96.3 to 98.3 |
| Lookup with planning (pixels) | 97.5% | 96.3 to 98.3 |
| Best possible | 97.5% | 96.3 to 98.3 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 0.0%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 31.3% (state), 10.1% (pixels). Planning on the recorded moves solves 97.5% (state), 97.5% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | ok | The training data contains a solution to 3.8% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | **flag** | The best known policy solves 97.5%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

Published model scores, on the 1000 tasks of this audit (seeds 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000 and 20000), compared task by task:

| Model | Solved | Against random actions, 0.0% | Against lookup (state), 31.3% | Against lookup (pixels), 10.1% | Against lookup with planning (state), 97.5% | Against lookup with planning (pixels), 97.5% |
| --- | ---: | --- | --- | --- | --- | --- |
| ETA-JEPA | 98% | +98 points, better (p < 0.001) | +66 points, better (p < 0.001) | +87 points, better (p < 0.001) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) |

### grid9-l2-far

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 0.0% | 0.0 to 0.4 |
| Lookup (state) | 31.9% | 29.1 to 34.9 |
| Lookup (pixels) | 0.0% | 0.0 to 0.4 |
| Lookup with planning (state) | 97.5% | 96.3 to 98.3 |
| Lookup with planning (pixels) | 0.0% | 0.0 to 0.4 |
| Best possible | 97.5% | 96.3 to 98.3 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 0.0%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 31.9% (state), 0.0% (pixels). Planning on the recorded moves solves 97.5% (state), 0.0% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | ok | The training data contains a solution to 0.0% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | **flag** | The best known policy solves 97.5%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

Published model scores, on the 1000 tasks of this audit (seeds 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000 and 20000), compared task by task:

| Model | Solved | Against random actions, 0.0% | Against lookup (state), 31.9% | Against lookup (pixels), 0.0% | Against lookup with planning (state), 97.5% | Against lookup with planning (pixels), 0.0% |
| --- | ---: | --- | --- | --- | --- | --- |
| ETA-JEPA | 98% | +98 points, better (p < 0.001) | +66 points, better (p < 0.001) | +98 points, better (p < 0.001) | +0 points, unclear (p = 1) | +98 points, better (p < 0.001) |

### grid9-l4-far

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 0.0% | 0.0 to 0.4 |
| Lookup (state) | 33.4% | 30.5 to 36.4 |
| Lookup (pixels) | 19.0% | 16.7 to 21.5 |
| Lookup with planning (state) | 97.4% | 96.2 to 98.2 |
| Lookup with planning (pixels) | 97.4% | 96.2 to 98.2 |
| Best possible | 97.8% | 96.7 to 98.5 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 0.0%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 33.4% (state), 19.0% (pixels). Planning on the recorded moves solves 97.4% (state), 97.4% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 21.4% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | **flag** | The best known policy solves 97.8%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

Published model scores, on the 1000 tasks of this audit (seeds 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000 and 20000), compared task by task:

| Model | Solved | Against random actions, 0.0% | Against lookup (state), 33.4% | Against lookup (pixels), 19.0% | Against lookup with planning (state), 97.4% | Against lookup with planning (pixels), 97.4% |
| --- | ---: | --- | --- | --- | --- | --- |
| ETA-JEPA | 98% | +98 points, better (p < 0.001) | +65 points, better (p < 0.001) | +80 points, better (p < 0.001) | +1 points, unclear (p = 0.9) | +1 points, unclear (p = 0.63) |
