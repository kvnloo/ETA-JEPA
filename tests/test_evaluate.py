"""The report of the audit, on counts whose answer is known, and on the counts in `results/`."""

import json
import shutil

import pytest
from wmaudit import Audit

from etajepa.evaluate import BEST, LOOKUP, NAME, PLANNED, RESULTS, TABLE, beside, listed, main, with_table, without


def planted(name: str, outcomes: dict[str, str]) -> Audit:
    """An audit of one draw, with a 1 or 0 for each task that each policy played."""
    solved = {policy: tasks.count("1") for policy, tasks in outcomes.items()}
    tasks = len(next(iter(outcomes.values())))
    return Audit(name, 25, tasks, 1, 1000, 60000, seeds=[1000], solved=solved, outcomes=outcomes)


def test_table_is_set_beside_wmaudits_lookup_that_plans():
    """In `near`, the table solves the tasks of wmaudit's lookup that plans, and its lookups that copy raise the flag
    too. In `far`, each of the two solves one task that the other does not, and only planning raises the flag."""
    near = {
        "random actions": "1000000000",
        "lookup (state)": "1111111110",
        LOOKUP: "1111111100",
        "lookup with planning (state)": "1111111111",
        PLANNED: "1111111111",
        BEST: "1111111111",
        NAME: "1111111111",
    }
    far = {
        "random actions": "0000000000",
        "lookup (state)": "1110000000",
        LOOKUP: "1100000000",
        "lookup with planning (state)": "1111111110",
        PLANNED: "1111111100",
        BEST: "1111111111",
        NAME: "1111111111",
    }
    tables = {"near": "1111111111", "far": "1111111010"}
    audits = [
        with_table(planted(name, outcomes), {"solved": tables[name].count("1"), "outcomes": tables[name]})
        for name, outcomes in (("near", near), ("far", far))
    ]
    text = beside(audits)
    assert "the two solve the same tasks on 1 of 2 benchmarks." in text
    assert "Tasks that only wmaudit's lookup solves, to those that only the table solves: 1 to 1 on far." in text
    assert text.endswith("On far, wmaudit's lookup flag is raised only by its lookups that plan.")
    assert "near" not in text


def test_wmaudits_report_gets_its_own_policies_only():
    outcomes = {"random actions": "10", LOOKUP: "11", PLANNED: "11", BEST: "11", NAME: "11"}
    result = with_table(planted("near", outcomes), {"solved": 1, "outcomes": "01"})
    assert list(result.solved) == ["random actions", LOOKUP, PLANNED, TABLE, BEST, NAME]
    reference = without(result, NAME, TABLE)
    assert list(reference.solved) == list(reference.outcomes) == ["random actions", LOOKUP, PLANNED, BEST]
    assert result.solved[TABLE] == 1 and result.outcomes[TABLE] == "01"  # The audit that it was taken from is whole.


def test_names_in_a_sentence():
    assert [listed(names) for names in (["a"], ["a", "b"], ["a", "b", "c"])] == ["a", "a and b", "a, b and c"]


def test_report_is_what_the_stored_counts_give(tmp_path):
    """`results/audit.md` and `results/audit.json` are what `evaluate` writes from the counts in `results/parts`, with
    the version of wmaudit that played them. Nothing is played again."""
    shutil.copytree(RESULTS / "parts", tmp_path / "parts")
    main(["--out", str(tmp_path)])
    for name in ("audit.md", "audit.json"):
        assert (tmp_path / name).read_text() == (RESULTS / name).read_text()


def test_counts_of_another_wmaudit_are_refused(tmp_path):
    """The first audit was played with wmaudit 0.2.0, whose counts name no version and lack the lookups that plan."""
    (tmp_path / "parts").mkdir()
    part = json.loads((RESULTS / "parts" / "grid9-l0.json").read_text())
    del part["wmaudit"]
    (tmp_path / "parts" / "grid9-l0.json").write_text(json.dumps(part))
    with pytest.raises(SystemExit, match="another version of wmaudit"):
        main(["grid9-l0", "--out", str(tmp_path)])
