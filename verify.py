#!/usr/bin/env python3
"""Verify every Terminal-Bench 4.1 CPU eval number in the Nanocode 1.0 blog post
directly from the raw per-trial JSONL files in data/.

Zero external dependencies (Python 3.9+ standard library only).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SUMMARY = ROOT / "summary"


def load_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def list_cost_usd(attempts: list[dict], rate: dict) -> float:
    total_in = sum((a.get("usage") or {}).get("input_tokens", 0) for a in attempts)
    total_cached = sum((a.get("usage") or {}).get("cached_tokens", 0) for a in attempts)
    total_out = sum((a.get("usage") or {}).get("output_tokens", 0) for a in attempts)
    uncached = total_in - total_cached
    assert uncached >= 0, f"cached_tokens ({total_cached}) > input_tokens ({total_in})"
    return (
        uncached * rate["uncached_input_usd"]
        + total_cached * rate["cached_input_usd"]
        + total_out * rate["output_usd"]
    ) / 1_000_000.0


def verify_pair(spec: dict, cpu_tasks: set[str], pricing: dict) -> tuple[dict, dict[str, int]]:
    source = spec["source"]
    expected = spec["expected"]
    per_task_passed: dict[str, int] = {t: 0 for t in cpu_tasks}

    if source == "nanoeval":
        run_dir = DATA / "nanoeval" / "runs" / spec["runs"][0]
        run_meta = load_json(run_dir / "run.json")
        attempts = [
            a for a in load_jsonl(run_dir / "attempts.jsonl")
            if a["agent_id"] == spec["agent_id"]
        ]
        resolved = attempts
        all_attempts = attempts
    elif source == "nanoeval_stitched":
        slots: dict[tuple[str, int], list[dict]] = {}
        all_attempts = []
        for rname in spec["runs"]:
            run_dir = DATA / "nanoeval" / "runs" / rname
            for a in load_jsonl(run_dir / "attempts.jsonl"):
                if a["agent_id"] != spec["agent_id"]:
                    continue
                all_attempts.append(a)
                slots.setdefault((a["task"], int(a["repeat"])), []).append(a)
        resolved = []
        for key in sorted(slots.keys()):
            cands = slots[key]
            settled = [c for c in cands if c["outcome"] in ("passed", "failed")]
            resolved.append(settled[-1] if settled else cands[-1])
        run_meta = None
    elif source == "harbor":
        hdir = DATA / "harbor" / spec["harbor_dir"]
        row_meta = load_json(hdir / "row.json")
        all_trials = load_jsonl(hdir / "trials.jsonl")
        resolved = [t for t in all_trials if t["cpu_subset"]]
        all_passed = sum(1 for t in all_trials if t["outcome"] == "passed")
        assert len(all_trials) == row_meta["harbor_66_task_metrics"]["n_trials"], (
            f"{spec['pair_id']}: expected {row_meta['harbor_66_task_metrics']['n_trials']} "
            f"Harbor trials, got {len(all_trials)}"
        )
        assert all_passed == row_meta["harbor_66_task_metrics"]["successes"], (
            f"{spec['pair_id']}: expected {row_meta['harbor_66_task_metrics']['successes']} "
            f"Harbor successes, got {all_passed}"
        )
        run_meta = row_meta
        all_attempts = all_trials
    else:
        raise ValueError(f"Unknown source: {source}")

    seen_slots: set[tuple[str, int]] = set()
    passed = failed = errored = 0
    for rec in resolved:
        task = rec["task"]
        rep = int(rec["repeat"])
        assert task in cpu_tasks, f"{spec['pair_id']}: unexpected non-CPU task {task}"
        slot = (task, rep)
        assert slot not in seen_slots, f"{spec['pair_id']}: duplicate slot {slot}"
        seen_slots.add(slot)
        if rec["outcome"] == "passed":
            passed += 1
            per_task_passed[task] += 1
        elif rec["outcome"] == "failed":
            failed += 1
        elif rec["outcome"] == "errored":
            errored += 1
        else:
            raise AssertionError(f"{spec['pair_id']}: unknown outcome {rec['outcome']}")

    total = len(resolved)
    assert total == 310, f"{spec['pair_id']}: expected 310 trials, got {total}"
    assert passed + failed + errored == 310
    assert len({t for t, _ in seen_slots}) == 62

    pass_rate_pct = 100.0 * passed / total
    cost_method = spec["cost_method"]
    extra_notes: dict[str, float | int] = {}

    if cost_method == "token_list_pricing":
        rate = pricing["models"][spec["model_id"]]
        total_spend_usd = list_cost_usd(resolved, rate)
        cost_per_pass_usd = total_spend_usd / passed
    elif cost_method == "token_list_pricing_stitched":
        rate = pricing["models"][spec["model_id"]]
        total_spend_usd = list_cost_usd(resolved, rate)
        cost_per_pass_usd = total_spend_usd / passed
        all_run_spend = list_cost_usd(all_attempts, rate)
        extra_notes["all_6_runs_raw_attempts"] = len(all_attempts)
        extra_notes["all_6_runs_spend_usd"] = round(all_run_spend, 2)
        extra_notes["all_6_runs_cost_per_pass_usd"] = round(all_run_spend / passed, 2)
    elif cost_method == "run_metered_model_usd":
        total_spend_usd = float(run_meta["spend"]["model_usd"])
        cost_per_pass_usd = total_spend_usd / passed
        extra_notes["unfinished_errored_rows"] = errored
    elif cost_method == "harbor_row_total_cost_over_successes":
        hm = run_meta["harbor_66_task_metrics"]
        total_spend_usd = float(hm["total_cost_usd"])
        cost_per_pass_usd = total_spend_usd / int(hm["successes"])
        extra_notes["harbor_66_task_successes"] = int(hm["successes"])
    else:
        raise ValueError(f"Unknown cost_method: {cost_method}")

    assert passed == expected["passed"], (
        f"{spec['pair_id']}: passed mismatch ({passed} != {expected['passed']})"
    )
    assert total == expected["total"], (
        f"{spec['pair_id']}: total mismatch ({total} != {expected['total']})"
    )
    assert round(pass_rate_pct, 1) == expected["pass_rate_pct"], (
        f"{spec['pair_id']}: pass_rate_pct mismatch "
        f"({round(pass_rate_pct, 1)} != {expected['pass_rate_pct']})"
    )
    assert round(cost_per_pass_usd, 2) == expected["cost_per_pass_usd"], (
        f"{spec['pair_id']}: cost_per_pass_usd mismatch "
        f"({round(cost_per_pass_usd, 2):.2f} != {expected['cost_per_pass_usd']:.2f})"
    )

    result = {
        "pair_id": spec["pair_id"],
        "harness": spec["harness"],
        "model": spec["model"],
        "source": source,
        "passed": passed,
        "failed": failed,
        "errored": errored,
        "total": total,
        "pass_rate_pct_exact": round(pass_rate_pct, 4),
        "pass_rate_pct_blog": round(pass_rate_pct, 1),
        "total_spend_usd": round(total_spend_usd, 2),
        "cost_per_pass_usd_exact": round(cost_per_pass_usd, 4),
        "cost_per_pass_usd_blog": round(cost_per_pass_usd, 2),
        "cost_method": cost_method,
        **extra_notes,
    }
    return result, per_task_passed


def verify_summaries(
    blog_table: list[dict],
    cpu_tasks: list[str],
    computed_per_task: dict[str, dict[str, int]],
) -> None:
    trials_csv = SUMMARY / "trials.csv"
    with trials_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3100, f"summary/trials.csv expected 3100 rows, got {len(rows)}"
    csv_counts: dict[str, dict[str, int]] = {
        s["pair_id"]: {t: 0 for t in cpu_tasks} for s in blog_table
    }
    for row in rows:
        csv_counts[row["pair_id"]][row["task"]] += int(row["passed"])
    assert csv_counts == computed_per_task, "summary/trials.csv disagrees with raw JSONL files"

    per_task_csv = SUMMARY / "per_task.csv"
    with per_task_csv.open("r", encoding="utf-8") as fh:
        pt_rows = list(csv.DictReader(fh))
    assert len(pt_rows) == 62, f"summary/per_task.csv expected 62 rows, got {len(pt_rows)}"
    for row in pt_rows:
        task = row["task"]
        for spec in blog_table:
            pid = spec["pair_id"]
            assert int(row[pid]) == computed_per_task[pid][task], (
                f"summary/per_task.csv mismatch at ({task}, {pid})"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit verified summary as JSON")
    args = parser.parse_args()

    tasks_doc = load_json(DATA / "tasks.json")
    pricing = load_json(DATA / "pricing.json")
    blog_table = load_json(DATA / "blog_table.json")

    cpu_tasks_list = sorted(item["task"] for item in tasks_doc["cpu_tasks"])
    assert len(cpu_tasks_list) == 62, f"Expected 62 CPU tasks, got {len(cpu_tasks_list)}"
    cpu_tasks = set(cpu_tasks_list)

    results = []
    computed_per_task: dict[str, dict[str, int]] = {}
    for spec in blog_table:
        res, pt = verify_pair(spec, cpu_tasks, pricing)
        results.append(res)
        computed_per_task[spec["pair_id"]] = pt

    verify_summaries(blog_table, cpu_tasks_list, computed_per_task)

    if args.json:
        print(json.dumps({"verified": True, "pairs": results}, indent=2))
        return 0

    header = (
        f"{'Harness':<12} {'Model':<16} {'Pass Rate':>16} "
        f"{'Err':>4} {'Spend ($)':>11} {'$/Pass':>8}  {'Source'}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        pr = f"{r['pass_rate_pct_blog']:.1f}% ({r['passed']}/{r['total']})"
        cpp = f"{r['cost_per_pass_usd_blog']:.2f}"
        print(
            f"{r['harness']:<12} {r['model']:<16} {pr:>16} "
            f"{r['errored']:>4} {r['total_spend_usd']:>11,.2f} "
            f"{'$' + cpp:>8}  {r['source']}"
        )
    print()
    print(
        f"OK: verified all {len(results)} pairs (3,100 trials across 62 Terminal-Bench 4.1 CPU tasks), "
        "exact parity with blog table and summary CSVs."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
