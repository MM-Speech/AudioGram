"""Command-line interface for the published text-only benchmark."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from . import reading, writing
from .render import candidate, write_json
from .tasks import READING, TASKS, WRITING, load_cases, messages

GROUPS = {"reading": READING, "writing": WRITING, "all": TASKS}


def parser():
    cli = argparse.ArgumentParser(prog="audiogram", description=__doc__)
    commands = cli.add_subparsers(required=True, dest="command")
    prompt = commands.add_parser("prompt", help="Print system and user messages for one case")
    render = commands.add_parser(
        "render", help="Execute Writing programs in an isolated machine you control"
    )
    score = commands.add_parser("score", help="Score predictions without running submitted Python")
    for p, tasks in [(prompt, TASKS), (render, [*WRITING, "writing"]), (score, [*TASKS, *GROUPS])]:
        p.add_argument("--data", type=Path, required=True, help="Dataset root containing audio_bench/")
        p.add_argument("--task", choices=tasks, required=True)
    for p in [render, score]:
        p.add_argument("--model", required=True, help="Submission directory name")
        p.add_argument("--outputs", type=Path, help="Defaults to DATA/outputs")
        p.add_argument(
            "--work", type=Path, default=Path("work"), help="Trusted render and metric cache"
        )
        p.add_argument("--out", type=Path, help="Write the detailed JSON report here")
    prompt.add_argument("--index", type=int, required=True)
    render.add_argument("--index", type=int, help="Render a single index")
    score.add_argument("--config", type=Path, help="Measure rendered audio using local scorer assets")
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    tasks = GROUPS.get(args.task, [args.task])
    summaries = {}
    reports = {}
    for task in tasks:
        cases = load_cases(args.data, task)
        if getattr(args, "index", None) is not None:
            if not 1 <= args.index <= len(cases):
                cli.error(f"Index must be between 1 and {len(cases)} for {task}")
            cases = [cases[args.index - 1]]
        if args.command == "prompt":
            print(json.dumps(messages(args.data, cases[0]), ensure_ascii=False, indent=2))
            return
        outputs = args.outputs or args.data / "outputs"
        if args.command == "render":
            rows = []
            for case in cases:
                _, receipt = candidate(case, outputs, args.model, args.work, build=True)
                rows.append({"id": case["id"], **receipt})
            reports[task] = {"cases": rows}
            summaries[task] = dict(Counter(row["status"] for row in rows))
        else:
            if task in READING:
                report = reading.evaluate(cases, outputs, args.model)
            else:
                report = writing.evaluate(cases, outputs, args.model, args.work, args.config)
            reports[task] = report
            summaries[task] = {
                k: report[k] for k in ("task_score", "processed_cases", "expected_cases")
            }
            if task in WRITING:
                summaries[task]["status"] = dict(Counter(r["status"] for r in report["cases"]))

    summary = {"model": args.model, "tasks": summaries}
    if args.command == "score":
        for name in ("writing", "reading"):
            group = GROUPS[name]
            if group.keys() <= reports.keys():
                values = [reports[t]["task_score"] for t in group]
                summary[name + "_average"] = fmean(values) if None not in values else None
    if args.out:
        write_json(args.out, {**summary, "tasks": reports})
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
