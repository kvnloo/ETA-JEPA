# Reference files

Unchanged copies of three files of [wmaudit](https://github.com/plouis01/wmaudit)'s repository at its version 0.4.0
(commit `ff860df`), under its MIT licence, Copyright (c) 2026 wmaudit contributors:

- `wmaudit-grid9.json` is its `reports/grid9.json`: wmaudit's own audit of the six levels of Grid9.
- `wmaudit-grid9-far.json` is its `reports/grid9-far.json`: the same with distant goals, on four levels.
- `cleanjepa-grid9-2026-12-06.json` is its `scores/grid9-cleanjepa-2026-12-06.json`: how many tasks the models of
  CleanJepa's published results solved. The file names its source and its licence, which is MIT too.

The first two were made with wmaudit 0.3.0, as they say: wmaudit 0.4.0 did not make them again. In the audit here,
which was played with wmaudit 0.4.0, its policies solved the same tasks as in these files, one for one.

`etajepa/evaluate.py` checks that wmaudit's policies solve exactly as many tasks in its audit as in the first two, and
sets the agent next to the scores in the third.
