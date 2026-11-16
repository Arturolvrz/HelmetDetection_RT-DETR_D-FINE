#!/usr/bin/env python3
"""Run an experiment plan: every recipe x every seed, then the comparison.

    python scripts/run_experiments.py --plan configs/experiments/paper.yaml
    python scripts/run_experiments.py --plan configs/experiments/paper.yaml --dry-run
    python scripts/run_experiments.py --plan configs/experiments/paper.yaml --seeds 0 --only ft lp

One training run per (experiment, seed), written to <output_dir>/<name>_s<seed>/.
Seeds run in the outer loop, so after the first seed a complete (if noisy)
comparison already exists. An experiment with `init_from` starts from the
best_model of that experiment's run with the same seed (LP-FT stage 2).

Resumable: a run with evaluation.json is skipped; one with results.json but no
evaluation.json is only re-evaluated; a folder with neither (an interrupted run)
is moved aside to <name>_s<seed>.incomplete-<time> and trained again. A failed
run does not stop the others; runs that depend on it are skipped.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_plan(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        plan = yaml.safe_load(fh) or {}
    for key in ("output_dir", "seeds", "experiments"):
        if key not in plan:
            raise SystemExit(f"ERROR: plan {path} is missing {key!r}")
    names = [e["name"] for e in plan["experiments"]]
    for e in plan["experiments"]:
        parent = e.get("init_from")
        if parent and (parent not in names or names.index(parent) >= names.index(e["name"])):
            raise SystemExit(f"ERROR: {e['name']} starts from {parent!r}, which must be listed before it.")
    return plan


def run_dir(plan: Dict[str, Any], name: str, seed: int) -> Path:
    out = Path(plan["output_dir"])
    return (out if out.is_absolute() else ROOT / out) / f"{name}_s{seed}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Subset of the plan's seeds.")
    parser.add_argument("--only", nargs="*", default=None, help="Subset of the plan's experiments.")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="Extra overrides for every run, e.g. runtime.device=cuda")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands; run nothing.")
    parser.add_argument("--skip-compare", action="store_true")
    args = parser.parse_args()

    args.plan = args.plan.resolve()     # the comparison step runs with cwd = project root
    plan = load_plan(args.plan)
    seeds = args.seeds if args.seeds is not None else list(plan["seeds"])
    experiments = [e for e in plan["experiments"] if not args.only or e["name"] in args.only]
    output_dir = Path(plan["output_dir"])
    status_path = (output_dir if output_dir.is_absolute() else ROOT / output_dir) / "_status.json"

    status: Dict[str, Any] = {}
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))

    total = len(seeds) * len(experiments)
    print(f"plan {plan.get('name', args.plan.stem)}: {len(experiments)} experiments x {len(seeds)} seeds = {total} runs")
    print(f"output: {output_dir}\n")

    failed: List[str] = []
    for seed in seeds:
        for exp in experiments:
            name, key = exp["name"], f"{exp['name']}_s{seed}"
            target = run_dir(plan, name, seed)
            banner = f"[{key}] {exp.get('label', name)}"

            stale = False
            if (target / "evaluation.json").is_file():
                parent = exp.get("init_from")
                if parent:
                    parent_results = run_dir(plan, parent, seed) / "results.json"
                    mine = json.loads((target / "results.json").read_text(encoding="utf-8")).get("init_from_run_id")
                    theirs = (json.loads(parent_results.read_text(encoding="utf-8")).get("run_id")
                              if parent_results.is_file() else None)
                    stale = mine != theirs
                if not stale:
                    print(f"{banner}: done, skipping")
                    continue
                print(f"{banner}: STALE, its {parent} stage was retrained since -> retraining")
                if not args.dry_run:
                    aside = target.with_name(f"{target.name}.stale-{datetime.now():%Y%m%d-%H%M%S}")
                    target.rename(aside)
                    print(f"{banner}: moved the stale run aside to {aside.name}")

            if (target / "results.json").is_file() and not stale:
                print(f"{banner}: trained but not evaluated -> evaluating")
                command = [sys.executable, str(ROOT / "scripts" / "evaluate_run.py"), str(target)]
            else:
                overrides = [f"seed={seed}", f"output_dir={output_dir.as_posix()}", *args.set, *exp.get("set", [])]
                parent = exp.get("init_from")
                if parent:
                    parent_best = run_dir(plan, parent, seed) / "best_model"
                    if not parent_best.is_dir() and not args.dry_run:
                        print(f"{banner}: SKIPPED, needs {parent_best} (did {parent}_s{seed} fail?)")
                        failed.append(key)
                        continue
                    overrides.append(f"model.name={parent_best.as_posix()}")
                if target.exists() and not args.dry_run:
                    aside = target.with_name(f"{target.name}.incomplete-{datetime.now():%Y%m%d-%H%M%S}")
                    target.rename(aside)
                    print(f"{banner}: moved an interrupted run aside to {aside.name}")
                command = [sys.executable, str(ROOT / "train.py"), "--config", str(ROOT / exp["config"]),
                           "--run-name", key, "--set", *overrides]

            print(f"{banner}\n  $ {' '.join(command)}")
            if args.dry_run:
                continue

            started = time.perf_counter()
            result = subprocess.run(command, cwd=ROOT)
            minutes = (time.perf_counter() - started) / 60
            ok = result.returncode == 0 and (target / "results.json").is_file()
            status[key] = {"ok": ok, "minutes": round(minutes, 1), "finished": datetime.now().isoformat(timespec="seconds"),
                           "evaluated": (target / "evaluation.json").is_file()}
            status_path.parent.mkdir(parents=True, exist_ok=True)
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
            if ok:
                print(f"  == {key} finished in {minutes:.1f} min\n")
            else:
                failed.append(key)
                print(f"  !! {key} exited with code {result.returncode} after {minutes:.1f} min\n")

    if args.dry_run:
        return 0
    if not args.skip_compare:
        print("\nBuilding the comparison ...")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_experiments.py"), "--plan", str(args.plan)],
                       cwd=ROOT)
    if failed:
        print(f"\nFailed or skipped: {', '.join(failed)}")
        return 1
    print("\nAll runs completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
