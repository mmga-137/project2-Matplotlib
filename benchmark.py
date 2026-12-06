"""Measure model operations and the full figure/GIF workflow on this computer."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter

import matplotlib
import numpy as np
import PIL
import sklearn
from sklearn.base import clone
from threadpoolctl import threadpool_info

from pipeline import fit_classifiers, prepare_data, probe_grid

ROOT = Path(__file__).resolve().parent


def cpu_name():
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor()


def summary(samples):
    return {"samples_s": samples, "mean_s": statistics.mean(samples),
            "stdev_s": statistics.stdev(samples), "min_s": min(samples),
            "max_s": max(samples), "median_s": statistics.median(samples)}


def measure(operation, repeats):
    operation()  # One unrecorded warm-up per operation.
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        operation()
        samples.append(perf_counter() - start)
    return summary(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--full-runs", type=int, default=3)
    args = parser.parse_args()
    if min(args.repeats, args.full_runs) < 2:
        parser.error("use at least two repeats/runs to compute a sample standard deviation")

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    _, X, y, train, validation, scaler = prepare_data()
    train_X = scaler.transform(X[train])
    grid = probe_grid(scaler)["standardized"]
    models = fit_classifiers(X, y, train, scaler)
    record = {
        "measured_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "environment": {"cpu": cpu_name(), "logical_cpus": os.cpu_count(),
                        "platform": platform.platform(), "python": platform.python_version(),
                        "numpy": np.__version__, "matplotlib": matplotlib.__version__,
                        "scikit_learn": sklearn.__version__, "Pillow": PIL.__version__,
                        "threadpools": threadpool_info()},
        "protocol": {"clock": "time.perf_counter wall time", "warmups_per_operation": 1,
                     "operation_repeats": args.repeats, "full_process_runs": args.full_runs,
                     "training_rows": len(train), "probability_queries_per_call": len(grid),
                     "operations_exclude": "imports, scaling, grid creation, validation and plotting",
                     "fit_scope": "clone + fit, without reusing trained weights",
                     "full_scope": "fresh Python process: imports, data, fitting, predictions, PNG/GIF/JSON/CSV writes",
                     "full_output": "9 PNGs, 61-frame GIF, metrics JSON, validation CSV",
                     "thread_settings": "library defaults; no affinity/frequency or thread limits imposed",
                     "conditions": "normal desktop session, sequential runs, OS/font caches may be warm"},
        "models": {},
    }
    for name, model in models.items():
        fit = measure(lambda: clone(model).fit(train_X, y[train]), args.repeats)
        query = measure(lambda: model.predict_proba(grid), args.repeats)
        record["models"][name] = {"fit": fit, "predict_proba": query}
        print(f"{name}: fit {fit['mean_s'] * 1000:.3f} ms; "
              f"19200 queries {query['mean_s'] * 1000:.3f} ms", flush=True)

    reference = json.loads((ROOT / "outputs/metrics.json").read_text(encoding="utf-8"))
    full_times = []
    with tempfile.TemporaryDirectory(prefix="project2-benchmark-") as temp:
        for run in range(1, args.full_runs + 1):
            output = Path(temp) / f"run-{run}"
            start = perf_counter()
            completed = subprocess.run(
                [sys.executable, str(ROOT / "main.py"), "--completed", "--out", str(output)],
                cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
            elapsed = perf_counter() - start
            (results / f"benchmark_run_{run}.txt").write_text(
                completed.stdout + completed.stderr, encoding="utf-8")
            completed.check_returncode()
            actual = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            for name in models:
                assert actual["classifiers"][name]["correct"] == reference["classifiers"][name]["correct"]
                assert actual["classifiers"][name]["confusion_matrix"] == reference["classifiers"][name]["confusion_matrix"]
            assert len(list(output.glob("*.png"))) == 9
            assert actual["saved_state_extension"]["all_history_rows_match"]
            full_times.append(elapsed)
            print(f"Full run {run}/{args.full_runs}: {elapsed:.3f} s; results match", flush=True)
    record["full_workflow"] = summary(full_times)
    record["full_runs_match_existing_results"] = True
    (results / "timings.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")

    # The report imports these measured values instead of maintaining a second copy.
    lines = [r"\begin{center}\small", r"\begin{tabular}{@{}lrr@{}}", r"\toprule",
             r"模型 & 拟合 105 行（ms） & 查询 19200 点（ms）\\\midrule"]
    for name, label in (("logistic", "逻辑回归"), ("forest", "随机森林")):
        values = record["models"][name]
        cells = [f"${values[op]['mean_s'] * 1000:.3f}\\pm{values[op]['stdev_s'] * 1000:.3f}$"
                 for op in ("fit", "predict_proba")]
        lines.append(label + " & " + " & ".join(cells) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}\end{center}"])
    full = record["full_workflow"]
    lines.append(r"\noindent 完整生成（含 61 帧 GIF）共测 " + str(args.full_runs)
                 + " 次，平均 $" + f"{full['mean_s']:.3f}\\pm{full['stdev_s']:.3f}"
                 + r"$ s，范围 " + f"{full['min_s']:.3f}--{full['max_s']:.3f}" + " s。")
    (ROOT / "report/timing_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved results/timings.json and report/timing_table.tex", flush=True)


if __name__ == "__main__":
    main()
