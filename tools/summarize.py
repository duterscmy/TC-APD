#!/usr/bin/env python3
"""Summarize accuracy, NFE and speedup for one experiment group.

Expected layout (produced by scripts/*):

    <group>/<benchmark>/<run_name>/run.log                     decoding log
    <group>/<benchmark>/<run_name>/<model>/results_<ts>.json   lm-eval results

* Accuracy is the benchmark's primary metric (x100).
* NFE is the mean of the per-sample "Model forward calls" lines in run.log.
* SpeedUp = NFE(standard) / NFE(run) for the same benchmark.
* Average: macro accuracy and macro NFE over benchmarks; the average SpeedUp
  is the ratio of macro-averaged NFEs (as in the paper).
* Runs named ``<name>_seed<k>`` are additionally aggregated as
  mean +- sample standard deviation (ddof = 1).

Usage: python tools/summarize.py outputs/main [--csv out.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import OrderedDict, defaultdict
from pathlib import Path

# benchmark -> ordered list of (column label, metric key prefix)
PRIMARY_METRICS = {
    "gsm8k": [("Acc", "exact_match,flexible-extract")],
    "math500": [("Acc", "math_verify,"), ("Acc", "exact_match,")],
    "math500_3shot": [("Acc", "math_verify,"), ("Acc", "exact_match,")],
    "humaneval": [("Pass@1", "pass@1,")],
    "ifeval": [("Inst", "inst_level_strict_acc,"), ("Prompt", "prompt_level_strict_acc,")],
    "arc_challenge": [("Acc", "exact_match,")],
    "xsum": [("R-1", "rouge1,"), ("R-2", "rouge2,")],
    "mgsm_zh": [("EM", "exact_match,flexible-extract"), ("EM", "exact_match,")],
}
BENCH_ORDER = ["gsm8k", "math500", "math500_3shot", "humaneval",
               "ifeval", "arc_challenge", "xsum", "mgsm_zh"]
NFE_PATTERN = re.compile(r"^(?:Model forward calls|Forward calls \(NFE\)):\s*(\d+)\s*$", re.M)
SEED_PATTERN = re.compile(r"^(.*)_seed(\d+)$")


def latest_results(run_dir: Path):
    files = sorted(run_dir.glob("*/results_*.json")) or sorted(run_dir.glob("results_*.json"))
    if not files:
        return None
    with files[-1].open() as stream:
        return json.load(stream)


def extract_metrics(bench: str, payload: dict) -> "OrderedDict[str, float]":
    results = next(iter(payload["results"].values()))
    metrics: "OrderedDict[str, float]" = OrderedDict()
    for label, prefix in PRIMARY_METRICS.get(bench, []):
        if label in metrics:
            continue
        key = next((k for k in results if k.startswith(prefix) and "stderr" not in k), None)
        if key is not None:
            metrics[label] = 100.0 * float(results[key])
    if not metrics:  # unknown benchmark: report every numeric metric
        for key, value in results.items():
            if "stderr" not in key and key != "alias" and isinstance(value, (int, float)):
                metrics[key] = 100.0 * float(value)
    return metrics


def mean_nfe(log_path: Path):
    if not log_path.is_file():
        return None
    values = [int(v) for v in NFE_PATTERN.findall(log_path.read_text(errors="replace"))]
    return statistics.fmean(values) if values else None


def collect(group: Path):
    table = defaultdict(dict)  # run -> bench -> {"metrics":..., "nfe":...}
    for log in sorted(group.glob("*/*/run.log")):
        run_dir = log.parent
        bench, run = run_dir.parent.name, run_dir.name
        payload = latest_results(run_dir)
        if payload is None:
            print(f"[warn] no results yet: {run_dir}")
            continue
        table[run][bench] = {"metrics": extract_metrics(bench, payload), "nfe": mean_nfe(log)}
    return table


def fmt(value, digits=2):
    return "-" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}"


def summarize(table):
    benches = sorted({b for runs in table.values() for b in runs},
                     key=lambda b: (BENCH_ORDER.index(b) if b in BENCH_ORDER else 99, b))
    standard = table.get("standard", {})
    rows = []
    for run, per_bench in table.items():
        row = {"run": run}
        accs, nfes, std_nfes = [], [], []
        for bench in benches:
            cell = per_bench.get(bench)
            if cell is None:
                continue
            for label, value in cell["metrics"].items():
                row[f"{bench}/{label}"] = value
            first = next(iter(cell["metrics"].values()), None)
            nfe = cell["nfe"]
            row[f"{bench}/NFE"] = nfe
            ref = standard.get(bench, {}).get("nfe")
            row[f"{bench}/SpeedUp"] = ref / nfe if ref and nfe else None
            if first is not None and nfe is not None and ref:
                accs.append(first)
                nfes.append(nfe)
                std_nfes.append(ref)
        if accs and len(accs) == len(benches):
            row["avg/Acc"] = statistics.fmean(accs)
            row["avg/NFE"] = statistics.fmean(nfes)
            row["avg/SpeedUp"] = statistics.fmean(std_nfes) / statistics.fmean(nfes)
        rows.append(row)

    # mean +- std over subset seeds
    seeded = defaultdict(list)
    for row in rows:
        match = SEED_PATTERN.match(row["run"])
        if match:
            seeded[match.group(1)].append(row)
    aggregates = []
    for base, members in sorted(seeded.items()):
        if len(members) < 2:
            continue
        agg = {"run": f"{base} (mean+-std, n={len(members)})"}
        keys = {k for m in members for k in m if k != "run"}
        for key in keys:
            values = [m[key] for m in members if m.get(key) is not None]
            if len(values) == len(members):
                agg[key] = (statistics.fmean(values), statistics.stdev(values))
        aggregates.append(agg)

    order = {"standard": 0}
    rows.sort(key=lambda r: (order.get(r["run"], 1), r["run"]))
    return benches, rows + aggregates


def to_markdown(benches, rows):
    columns = []
    for bench in benches + ["avg"]:
        labels = []
        for row in rows:
            for key in row:
                if key.startswith(bench + "/") and key.split("/", 1)[1] not in labels:
                    labels.append(key.split("/", 1)[1])
        tail = [l for l in ("NFE", "SpeedUp") if l in labels]
        labels = [l for l in labels if l not in ("NFE", "SpeedUp")] + tail
        columns += [f"{bench}/{label}" for label in labels]

    def cell(value, key):
        if isinstance(value, tuple):
            return f"{value[0]:.2f} ± {value[1]:.2f}"
        if key.endswith("SpeedUp"):
            return "-" if value is None else f"x{value:.2f}"
        return fmt(value)

    lines = ["| Method | " + " | ".join(columns) + " |",
             "|---|" + "---:|" * len(columns)]
    for row in rows:
        lines.append("| " + row["run"] + " | " + " | ".join(cell(row.get(c), c) for c in columns) + " |")
    return "\n".join(lines), columns


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("group", type=Path, help="experiment group directory, e.g. outputs/main")
    parser.add_argument("--csv", type=Path, help="also write the table as CSV")
    args = parser.parse_args()

    table = collect(args.group)
    if not table:
        print(f"No finished runs under {args.group}")
        return
    benches, rows = summarize(table)
    markdown, columns = to_markdown(benches, rows)
    print(f"\n## {args.group}\n")
    print(markdown)
    (args.group / "summary.md").write_text(markdown + "\n")
    csv_path = args.csv or args.group / "summary.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run"] + columns)
        for row in rows:
            writer.writerow([row["run"]] + [
                (f"{row[c][0]:.4f}+-{row[c][1]:.4f}" if isinstance(row.get(c), tuple) else row.get(c, ""))
                for c in columns
            ])


if __name__ == "__main__":
    main()
