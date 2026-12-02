"""Generate Tasks 1-4 and write reproducible validation results."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import PIL
import sklearn
from sklearn.metrics import confusion_matrix

from extension import replay_learning
from pipeline import fit_binary, fit_classifiers, prepare_data, probe_grid
from tasks import (CLASS_NAMES, boundary_mesh, plot_boundary_3d, plot_probabilities,
                   plot_probability_3d, plot_regions, set_plot_style)

ROOT = Path(__file__).resolve().parent


def _save(fig, output, name):
    fig.savefig(output / (name + ".png"), dpi=180)
    plt.close(fig)
    print("SAVED", name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument("--completed", action="store_true", help="fail if a required call is unfinished")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    set_plot_style()
    iris, X, y, train, validation, scaler = prepare_data()
    models = fit_classifiers(X, y, train, scaler)
    grid = probe_grid(scaler)
    metrics = {
        "checked_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "matplotlib": matplotlib.__version__, "scikit_learn": sklearn.__version__,
                        "Pillow": PIL.__version__, "platform": platform.platform()},
        "split": {"random_state": 42, "train_count": len(train), "validation_count": len(validation),
                  "train_indices": train.tolist(), "validation_indices": validation.tolist(),
                  "train_per_class": np.bincount(y[train]).tolist(),
                  "validation_per_class": np.bincount(y[validation]).tolist(),
                  "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist()},
        "grid": {"shape": list(grid["xx"].shape), "probe_count": len(grid["raw"]),
                 "petal_length_cm": [0.6, 7.3], "petal_width_cm": [-0.1, 2.8]},
        "classifiers": {},
    }
    predictions = []
    rendered = {}
    for name, model in models.items():
        probabilities = model.predict_proba(grid["standardized"])
        region = model.classes_[probabilities.argmax(axis=1)].reshape(grid["xx"].shape)
        predicted = model.predict(scaler.transform(X[validation]))
        wrong = validation[predicted != y[validation]]
        correct = int((predicted == y[validation]).sum())
        accuracy = correct / len(validation)
        title = "Logistic regression" if name == "logistic" else "Random forest"
        print(f"{name} validation accuracy {correct}/{len(validation)} = {accuracy:.6f}", flush=True)
        metrics["classifiers"][name] = {
            "parameters": {"max_iter": 500} if name == "logistic" else
                          {"n_estimators": 100, "random_state": 42},
            "classes": model.classes_.tolist(), "correct": correct, "total": len(validation),
            "accuracy": accuracy, "confusion_matrix": confusion_matrix(y[validation], predicted).tolist(),
            "misclassified_original_indices": wrong.tolist(),
            "max_probability_sum_error": float(np.abs(probabilities.sum(axis=1) - 1).max()),
        }
        for index, guess in zip(validation, predicted):
            predictions.append({"model": name, "iris_index": int(index),
                                "petal_length_cm": float(X[index, 0]), "petal_width_cm": float(X[index, 1]),
                                "actual": CLASS_NAMES[y[index]], "predicted": CLASS_NAMES[guess],
                                "correct": bool(guess == y[index])})
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        plot_regions(ax, grid["xx"], grid["yy"], region, X, y)
        ax.set_title(f"{title} | validation {correct}/45 ({accuracy:.1%})", pad=12)
        _save(fig, args.out, name + "_regions")
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained", sharex=True, sharey=True)
        names = iris.target_names[model.classes_]
        plot_probabilities(axes, grid["xx"], grid["yy"], probabilities.reshape(*grid["xx"].shape, -1), names)
        fig.suptitle(title + " | Class probabilities on the same probe grid", fontsize=13)
        _save(fig, args.out, name + "_probabilities")
        rendered[name] = (region, wrong, title)

    # A report comparison marks only held-out errors; class points still show all flowers.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharex=True, sharey=True)
    for ax, (name, (region, wrong, title)) in zip(axes, rendered.items()):
        plot_regions(ax, grid["xx"], grid["yy"], region, X, y)
        ax.scatter(X[wrong, 0], X[wrong, 1], marker="x", s=80, c="#ac2840",
                   linewidths=1.6, label="Validation error", zorder=5)
        ax.set_title(f"{title}: {metrics['classifiers'][name]['correct']}/45 correct", fontsize=11)
        ax.legend(loc="upper left", fontsize=7, title="Observed species / errors", title_fontsize=7)
    fig.suptitle("Task 1 | Same split, coordinates and class colors", fontsize=13)
    _save(fig, args.out, "classifier_comparison")

    model3, X3, y3 = fit_binary(iris)
    w, b = model3.coef_[0], float(model3.intercept_[0])
    mesh = boundary_mesh(model3, X3)
    plane_points = np.column_stack([coordinate.ravel() for coordinate in mesh])
    residual = model3.decision_function(plane_points)
    point = np.array([3.0, 5.0, -(w[0] * 3 + w[1] * 5 + b) / w[2]])
    metrics["binary_3d"] = {
        "classes": model3.classes_.tolist(), "sample_count": len(y3),
        "feature_order": [iris.feature_names[i] for i in (1, 2, 3)],
        "units": "cm (raw, no 2D scaler)", "weights": w.tolist(), "intercept": b,
        "max_plane_score_residual": float(np.abs(residual).max()),
        "max_plane_probability_error": float(np.abs(model3.predict_proba(plane_points)[:, 1] - 0.5).max()),
        "example_boundary_point": point.tolist(),
        "example_probability": model3.predict_proba(point[None]).tolist()[0],
        "note": "Fitted to all 100 non-setosa flowers; no held-out evaluation for this 3D model.",
    }
    fig = plt.figure(figsize=(8, 6), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    plot_boundary_3d(ax, model3, X3, y3)
    _save(fig, args.out, "boundary_3d")
    fig = plt.figure(figsize=(8.5, 6), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    plot_probability_3d(ax, model3, X3, y3)
    _save(fig, args.out, "probability_3d")

    metrics["saved_state_extension"] = replay_learning(
        ROOT, args.out, grid, X, y, train, validation, scaler)
    print("SAVED learning_snapshots, learning_accuracy and learning_replay.gif", flush=True)
    with (args.out / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    (args.out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.completed:
        required = ("logistic_regions.png", "logistic_probabilities.png", "forest_regions.png",
                    "forest_probabilities.png", "boundary_3d.png", "probability_3d.png",
                    "learning_snapshots.png", "learning_accuracy.png", "learning_replay.gif")
        for filename in required:
            if not (args.out / filename).is_file():
                raise RuntimeError("Missing required output: " + filename)
    print("Unfinished plotting calls: 0", flush=True)
    print("All Tasks 1-4 generated in", args.out, flush=True)


if __name__ == "__main__":
    main()
