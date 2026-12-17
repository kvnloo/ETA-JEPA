"""Audit the trained agents with wmaudit: `python -m etajepa.evaluate`.

Each agent plays fresh tasks of its level, next to wmaudit's policies that learn nothing: random moves, the lookups in
the training data, and the best possible policy. The bar was set before the first run:

- wherever the lookup that sees the images solves fewer tasks than the best possible policy, the agent solves more
  than that lookup (McNemar's exact test on the same tasks, p < 0.05 after Holm's correction);
- on every benchmark, the agent is within 2 percentage points of the best possible policy.

That lookup is wmaudit's `lookup (pixels)`, which copies recorded actions: the only one with the images that wmaudit
had then.

A table of the training frames plays the same tasks (`table.Table`). It learns nothing either, and remembers more than
the lookups that copy: it was added after the audit, to show what memory with planning explains. Since its version
0.3.0, wmaudit has a policy of that kind too, `lookup with planning`. Its report lists that one, and says how the
table compares with it. The bar is as it was.

The result of each benchmark is kept in `results/parts`, so a run that stops can go on where it was.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

from wmaudit import Audit, audit, rollout, stats
from wmaudit.audit import PLANNING
from wmaudit.benchmarks import GRID9, GRID9_FAR
from wmaudit.benchmarks.grid9 import Grid9
from wmaudit.report import SIGNIFICANT, Scores, markdown, table

from etajepa.policy import Agent, CleanJepaPolicy, Planner
from etajepa.table import Table
from etajepa.train import RUNS, load

NAME = "ETA-JEPA"
LOOKUP, BEST = "lookup (pixels)", "best possible"
PLANNED = f"{PLANNING} (pixels)"  # wmaudit's policy of the table's kind, with the table's inputs: the images.
TABLE = "table"  # `table.Table` in an audit, for `verdicts`. Not one of wmaudit's policies, so not in its report.
MARGIN = 0.02  # How far below the best possible policy the agent may be.
BENCHMARKS = {f"grid9-{level}": (level, False) for level in GRID9} | {
    f"grid9-{level}-far": (level, True) for level in GRID9_FAR
}
ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
# Copies of files in wmaudit's repository at v0.4.0: its own audits of Grid9, with the same seeds, and the scores
# that CleanJepa published.
REPORTS = [ROOT / "reference" / "wmaudit-grid9.json", ROOT / "reference" / "wmaudit-grid9-far.json"]
PUBLISHED = ROOT / "reference" / "cleanjepa-grid9-2026-12-06.json"


def run(benchmark: str, seeds: list[int], prefix: str = "") -> dict:
    """Audit one benchmark, with the agent of its level as one more policy. Then let the agent play the 50 tasks of
    CleanJepa's published results, in CleanJepa's own loop."""
    level, far = BENCHMARKS[benchmark]
    agent = Agent(load(RUNS / f"{prefix}{level}.pt"))
    result = audit(lambda seed: Grid9(level, seed, far=far), seeds, policies={NAME: Planner(agent)})
    bench = Grid9(level, far=far)
    theirs = bench.tasks.rollout(CleanJepaPolicy(agent, bench.budget), bench.budget)
    graph = {"states": agent.graph.count, "from the training data": len(agent.model.known), "closed": agent.closed}
    published = {"solved": int(theirs["success"].sum()), "tasks": len(theirs["success"])}
    counts = {key: value for key, value in asdict(result).items() if value is not None}  # As in wmaudit's reports.
    return {"wmaudit": version("wmaudit"), "audit": counts, "published": published, "graph": graph}


def remember(benchmark: str, seeds: list[int]) -> dict:
    """What the table of the training frames solves on the tasks of the audit."""
    level, far = BENCHMARKS[benchmark]
    policy = Table(level)
    solved = [rollout(Grid9(level, seed, far=far), policy) for seed in seeds]
    outcomes = "".join("01"[int(s)] for run in solved for s in run)
    return {"solved": outcomes.count("1"), "outcomes": outcomes, "distinct training frames": len(policy.known)}


def with_table(result: Audit, remembered: dict) -> Audit:
    """An audit with the table among its policies, before the best possible one."""
    solved, outcomes = {}, {}
    for name in result.solved:
        if name == BEST:
            solved[TABLE], outcomes[TABLE] = remembered["solved"], remembered["outcomes"]
        solved[name], outcomes[name] = result.solved[name], result.outcomes[name]
    return replace(result, solved=solved, outcomes=outcomes)


def without(result: Audit, *policies: str) -> Audit:
    """An audit without some of its policies."""
    solved = {name: count for name, count in result.solved.items() if name not in policies}
    return replace(result, solved=solved, outcomes={name: result.outcomes[name] for name in solved})


def lookup_flag(result: Audit) -> bool:
    """Whether wmaudit flags that memory explains most of what can be scored on a benchmark."""
    return any(check.flagged for check in result.checks() if check.name == "Lookup")


def verdicts(audits: list[Audit]) -> list[dict]:
    """The agent against the bar, on each benchmark, and against the table."""
    rows = []
    for result in audits:
        agent, lookup, memory = ([c == "1" for c in result.outcomes[name]] for name in (NAME, LOOKUP, TABLE))
        rows.append(
            {
                "benchmark": result.name,
                "agent": result.rate(NAME),
                "interval": stats.wilson(result.solved[NAME], result.total),
                "lookup": result.rate(LOOKUP),
                "best": result.rate(BEST),
                "lookup below best": result.solved[LOOKUP] < result.solved[BEST],
                "p": stats.mcnemar(agent, lookup),
                "only agent": sum(a and not b for a, b in zip(agent, lookup)),
                "only lookup": sum(b and not a for a, b in zip(agent, lookup)),
                "table": result.rate(TABLE),
                "only agent, not table": sum(a and not b for a, b in zip(agent, memory)),
                "only table": sum(b and not a for a, b in zip(agent, memory)),
            }
        )
    tested = [row for row in rows if row["lookup below best"]]
    for row, p in zip(tested, stats.holm([row["p"] for row in tested])):
        row["p"] = p
    for row in rows:
        row["beats lookup"] = not row["lookup below best"] or (row["agent"] > row["lookup"] and row["p"] < SIGNIFICANT)
        row["near best"] = row["best"] - row["agent"] <= MARGIN
    return rows


def percent(rate: float) -> str:
    return f"{100 * rate:.1f}%"


def summary(rows: list[dict]) -> str:
    """The verdicts as a Markdown table, and whether the bar is cleared."""
    cells = []
    for row in rows:
        low, high = row["interval"]
        if row["lookup below best"]:
            p = "p < 0.001" if row["p"] < 0.001 else f"p = {row['p']:.2g}"
            against = f"{'yes' if row['beats lookup'] else 'no'}: {row['only agent']} to {row['only lookup']}, {p}"
        else:
            against = "the lookup is at the ceiling"
        gap = 100 * (row["best"] - row["agent"])
        gap = f"{-gap:.1f} points above" if gap < -0.05 else f"{abs(gap):.1f} points below"
        cells.append(
            [
                row["benchmark"],
                percent(row["agent"]),
                f"{100 * low:.1f} to {100 * high:.1f}",
                percent(row["lookup"]),
                percent(row["best"]),
                against,
                f"{'yes' if row['near best'] else 'no'}: {gap}",
                percent(row["table"]),
                f"{row['only agent, not table']} to {row['only table']}",
            ]
        )
    header = [
        "Benchmark",
        NAME,
        "95% interval",
        "Lookup (pixels)",
        "Best possible",
        "Above the lookup (tasks that only one of the two solves)",
        f"Within {100 * MARGIN:.0f} points of the best",
        "Table of the training frames",
        "Tasks that only the agent solves, to those that only the table solves",
    ]
    cleared = sum(row["beats lookup"] and row["near best"] for row in rows)
    text = f"The bar is cleared on {cleared} of {len(rows)} benchmarks.\n\n" + table(header, cells)
    tight = [row["benchmark"] for row in rows if not row["beats lookup"] and row["best"] - row["lookup"] <= MARGIN]
    if tight:
        text += (
            f"\n\nOn {' and '.join(tight)}, the lookup is itself within {100 * MARGIN:.0f} points of the best possible "
            "policy, so few tasks are left on which an agent could do better than it, too few for the first test. "
            "The bar was written before the first run and stands as written: there it asked for more than the tasks "
            "can show."
        )
    return text + (
        "\n\nThe table of the training frames is not part of the bar. It learns nothing: the distinct training frames "
        "are its states, the moves recorded between them its model, and it plans on them as the agent plans on its "
        "graph (`table.Table`). Where it solves as much as the agent, memory with planning explains the score, and "
        "the world model had nothing to add."
    )


def beside(audits: list[Audit]) -> str:
    """What stands above wmaudit's report: why the table of the training frames is not in it, how the table compares
    with wmaudit's lookup that plans on the same images, and where only wmaudit's lookups that plan raise its flag."""
    apart = []
    for result in audits:
        theirs, ours = result.outcomes[PLANNED], result.outcomes[TABLE]
        only = [sum(a == "1" and b == "0" for a, b in zip(x, y)) for x, y in ((theirs, ours), (ours, theirs))]
        if any(only):
            apart.append(f"{only[0]} to {only[1]} on {result.name}")
    text = (
        f"The policies in this report are wmaudit's own. Since its version 0.3.0 they include `{PLANNING}`, which "
        "plans on the recorded moves, like the table of the training frames above (`table.Table`). So the table is not "
        f"listed again. With the images, the two solve the same tasks on {len(audits) - len(apart)} of {len(audits)} "
        "benchmarks."
    )
    if apart:
        text += f" Tasks that only wmaudit's lookup solves, to those that only the table solves: {listed(apart)}."
    reference = [without(result, NAME, TABLE) for result in audits]
    copying = [without(result, *(name for name in result.solved if name.startswith(PLANNING))) for result in reference]
    raised = [r.name for r, copies in zip(reference, copying) if lookup_flag(r) and not lookup_flag(copies)]
    if raised:
        text += f" On {listed(raised)}, wmaudit's lookup flag is raised only by its lookups that plan."
    return text


def listed(names: list[str]) -> str:
    """Names as they stand in a sentence: "a, b and c"."""
    *first, last = names
    return f"{', '.join(first)} and {last}" if first else last


def same_as_reports(audits: list[Audit]) -> str:
    """Whether wmaudit's own policies solved as many tasks here as in wmaudit's stored reports, which used the same
    seeds if they have as many runs."""
    stored = {entry["name"]: entry for path in REPORTS for entry in json.loads(path.read_text())["results"]}
    differ = []
    for result in audits:
        before = stored[result.name]
        if (before["runs"], before["tasks"]) != (result.runs, result.tasks):
            return "wmaudit's stored reports have another number of tasks, so their counts are not compared."
        differ += [
            f"{result.name}, {name}" for name, solved in before["solved"].items() if result.solved[name] != solved
        ]
    if differ:
        return "wmaudit's own policies differ from its stored reports on: " + "; ".join(differ) + "."
    return "wmaudit's own policies solved exactly as many tasks as in its reports (`reference/wmaudit-grid9*.json`)."


def on_published(parts: dict[str, dict]) -> str:
    """The agent on the 50 tasks of CleanJepa's published results, next to the best model published for each level."""
    scores = json.loads(PUBLISHED.read_text())
    rows = []
    for benchmark, part in parts.items():
        theirs = scores["solved"].get(benchmark, {})
        best = max(theirs.values(), default=None)
        names = ", ".join(name for name, solved in theirs.items() if solved == best)
        rows.append(
            [
                benchmark,
                f"{part['published']['solved']} of {part['published']['tasks']}",
                f"{best} of {scores['tasks']} ({names})" if theirs else "none published",
            ]
        )
    text = "On the 50 tasks of CleanJepa's published results (seed 0), through CleanJepa's own loop:"
    return text + "\n\n" + table(["Benchmark", NAME, "Best published model"], rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Audit the trained agents with wmaudit.")
    parser.add_argument("benchmarks", nargs="*", default=list(BENCHMARKS), help="default: all ten")
    parser.add_argument("--runs", type=int, default=20, help="draws of 50 tasks, with wmaudit's seeds (default: 20)")
    parser.add_argument("--prefix", default="", help="the runs are called PREFIX + level")
    parser.add_argument("--out", type=Path, default=RESULTS, help="folder for the report (default: results)")
    args = parser.parse_args(argv)
    seeds = [1000 * (run + 1) for run in range(args.runs)]  # Those of `wmaudit --runs`.
    parts = {}
    for benchmark in args.benchmarks:
        path = args.out / "parts" / f"{benchmark}.json"
        if not path.exists():
            started = time.time()
            part = run(benchmark, seeds, args.prefix)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(part, indent=1) + "\n")
            print(f"{benchmark}: {part['audit']['solved']} ({time.time() - started:.0f} s)", flush=True)
        part = json.loads(path.read_text())
        if "table" not in part:
            started = time.time()
            part["table"] = remember(benchmark, seeds)
            path.write_text(json.dumps(part, indent=1) + "\n")
            print(
                f"{benchmark}: the table solves {part['table']['solved']} ({time.time() - started:.0f} s)", flush=True
            )
        parts[benchmark] = part
    if any(part.get("wmaudit") != version("wmaudit") for part in parts.values()):
        raise SystemExit(f"{args.out}/parts holds results of another version of wmaudit: move them away")
    audits = [with_table(Audit(**part["audit"]), part["table"]) for part in parts.values()]
    if any(result.seeds != seeds for result in audits):
        raise SystemExit(f"{args.out}/parts holds results of other seeds: move them away, or pass their --runs")
    rows = verdicts(audits)
    # wmaudit's report has its own policies only. The agent is a model whose score is published, and the table is ours.
    reference = [without(result, NAME, TABLE) for result in audits]
    scores = Scores(
        audits[0].total,
        {result.name: {NAME: result.solved[NAME]} for result in audits},
        seeds,
        {result.name: {NAME: result.outcomes[NAME]} for result in audits},
    )
    report = "\n\n".join(
        [
            f"# {NAME} on Grid9",
            f"{args.runs} draws of {audits[0].tasks} fresh tasks for each benchmark, with wmaudit's seeds. Played with "
            f"wmaudit {version('wmaudit')}.",
            summary(rows),
            same_as_reports(audits),
            on_published(parts),
            markdown(reference, scores)
            .replace("# Benchmark audit", f"## wmaudit's report\n\n{beside(audits)}", 1)
            .replace("\n## ", "\n### "),
        ]
    )
    (args.out / "audit.md").write_text(report)
    (args.out / "audit.json").write_text(json.dumps({"verdicts": rows, "parts": parts}, indent=1) + "\n")
    print(summary(rows))


if __name__ == "__main__":
    main()
