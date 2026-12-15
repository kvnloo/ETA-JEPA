"""Audit the trained agents with wmaudit: `python -m etajepa.evaluate`.

Each agent plays fresh tasks of its level, next to wmaudit's policies that learn nothing: random moves, the lookups in
the training data, and the best possible policy. The bar was set before the first run:

- wherever the lookup that sees the images solves fewer tasks than the best possible policy, the agent solves more
  than that lookup (McNemar's exact test on the same tasks, p < 0.05 after Holm's correction);
- on every benchmark, the agent is within 2 percentage points of the best possible policy.

A table of the training frames plays the same tasks (`table.Table`). It learns nothing either, and remembers more than
the lookups: it was added after the audit, to show what memory with planning explains. The bar is as it was.

The result of each benchmark is kept in `results/parts`, so a run that stops can go on where it was.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from wmaudit import Audit, audit, rollout, stats
from wmaudit.benchmarks import GRID9, GRID9_FAR
from wmaudit.benchmarks.grid9 import Grid9
from wmaudit.report import SIGNIFICANT, Scores, markdown, table

from etajepa.policy import Agent, CleanJepaPolicy, Planner
from etajepa.table import Table
from etajepa.train import RUNS, load

NAME = "ETA-JEPA"
LOOKUP, BEST = "lookup (pixels)", "best possible"
TABLE = "lookup (table)"  # Not one of wmaudit's policies: `table.Table`, named so that its report lists it with them.
NOTE = f"`{TABLE}` is not one of wmaudit's policies: it is the table of the training frames (`table.Table`)."
MARGIN = 0.02  # How far below the best possible policy the agent may be.
BENCHMARKS = {f"grid9-{level}": (level, False) for level in GRID9} | {
    f"grid9-{level}-far": (level, True) for level in GRID9_FAR
}
ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
# Copies of files in wmaudit's repository at v0.2.0: its own audits of Grid9, with the same seeds, and the scores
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
    return {"audit": asdict(result), "published": published, "graph": graph}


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


def without(result: Audit, policy: str) -> Audit:
    """An audit without one of its policies."""
    solved = {name: count for name, count in result.solved.items() if name != policy}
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
    audits = [with_table(Audit(**part["audit"]), part["table"]) for part in parts.values()]
    if any(result.seeds != seeds for result in audits):
        raise SystemExit(f"{args.out}/parts holds results of other seeds: move them away, or pass their --runs")
    rows = verdicts(audits)
    # For wmaudit's report, the agent is a model whose score is published, not one of the policies that learn nothing.
    reference = [without(result, NAME) for result in audits]
    raised = [r.name for r in reference if lookup_flag(r) and not lookup_flag(without(r, TABLE))]
    note = NOTE
    if raised:
        note += (
            f" Counted as a lookup, it raises wmaudit's lookup flag on {' and '.join(raised)}, where wmaudit's own "
            "lookups do not."
        )
    scores = Scores(
        audits[0].total,
        {result.name: {NAME: result.solved[NAME]} for result in audits},
        seeds,
        {result.name: {NAME: result.outcomes[NAME]} for result in audits},
    )
    report = "\n\n".join(
        [
            f"# {NAME} on Grid9",
            f"{args.runs} draws of {audits[0].tasks} fresh tasks for each benchmark, with wmaudit's seeds.",
            summary(rows),
            same_as_reports(audits),
            on_published(parts),
            markdown(reference, scores)
            .replace("# Benchmark audit", f"## wmaudit's report\n\n{note}", 1)
            .replace("\n## ", "\n### "),
        ]
    )
    (args.out / "audit.md").write_text(report)
    (args.out / "audit.json").write_text(json.dumps({"verdicts": rows, "parts": parts}, indent=1) + "\n")
    print(summary(rows))


if __name__ == "__main__":
    main()
