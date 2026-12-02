"""Task 4: replay supplied linear-classifier states; do not retrain them."""
from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

from tasks import CLASS_COLORS, draw_frame


def replay_learning(root, output_dir, grid, X, y, train, validation, scaler):
    with np.load(Path(root) / "data/learning_states.npz", allow_pickle=False) as states:
        weights, biases = states["weights"].copy(), states["biases"].copy()
    history = np.genfromtxt(Path(root) / "data/learning_history.csv", delimiter=",", names=True)
    if weights.shape != (301, 2, 3) or biases.shape != (301, 3):
        raise ValueError("expected 301 saved states with two features and three classes")
    labels = (np.einsum("nd,edc->enc", scaler.transform(X), weights)
              + biases[:, None, :]).argmax(axis=-1)
    train_accuracy = (labels[:, train] == y[train]).mean(axis=1)
    validation_accuracy = (labels[:, validation] == y[validation]).mean(axis=1)
    np.testing.assert_allclose(history["epoch"], np.arange(301), atol=0, rtol=0)
    np.testing.assert_allclose(train_accuracy, history["train_accuracy"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(validation_accuracy, history["val_accuracy"], atol=1e-12, rtol=0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained", sharex=True, sharey=True)
    for ax, epoch in zip(axes, (0, 15, 300)):
        draw_frame(ax, (weights[epoch], biases[epoch]), grid, grid["xx"].shape, X, y)
        ax.set_title(f"Saved epoch {epoch}\nValidation: {validation_accuracy[epoch]:.1%}", fontsize=11)
        if ax is not axes[0]:
            ax.get_legend().remove()
            ax.set_ylabel("")
    fig.suptitle("Task 4 | Saved-state replay on the same coordinate grid", fontsize=13)
    fig.savefig(output_dir / "learning_snapshots.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    epochs = np.arange(len(weights))
    ax.plot(epochs, train_accuracy, color=CLASS_COLORS[0], label="Training (105 flowers)", lw=2)
    ax.plot(epochs, validation_accuracy, color=CLASS_COLORS[1],
            label="Validation (45 flowers)", ls="--", lw=2)
    for epoch in (0, 15, 300):
        ax.axvline(epoch, color="#d5dce0", linewidth=0.8, zorder=0)
    ax.set(xlim=(-3, 310), ylim=(0, 1.04), xlabel="Saved epoch",
           ylabel="Accuracy", title="Task 4 | Accuracy of the saved classifier states")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower right")
    ax.annotate(f"Final train: {train_accuracy[-1]:.1%}\nFinal validation: {validation_accuracy[-1]:.1%}",
                xy=(300, validation_accuracy[-1]), xytext=(165, 0.65),
                arrowprops={"arrowstyle": "->", "color": "#667781"}, fontsize=10)
    fig.savefig(output_dir / "learning_accuracy.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.8), layout="constrained")
    displayed_epochs = list(range(0, 301, 5))

    def update(epoch):
        ax.clear()
        draw_frame(ax, (weights[epoch], biases[epoch]), grid, grid["xx"].shape, X, y)
        ax.set_title(f"Saved epoch {epoch:3d} | train {train_accuracy[epoch]:.1%} | "
                     f"validation {validation_accuracy[epoch]:.1%}", fontsize=11)
        return ()

    movie = animation.FuncAnimation(fig, update, frames=displayed_epochs,
                                   interval=125, blit=False, repeat=True)
    movie.save(output_dir / "learning_replay.gif", writer=animation.PillowWriter(fps=8), dpi=90)
    plt.close(fig)
    return {
        "state_count": len(weights), "replayed_epochs": displayed_epochs,
        "all_history_rows_match": True, "history_tolerance": 1e-12,
        "selected_states": [
            {"epoch": e, "train_correct": int((labels[e, train] == y[train]).sum()),
             "validation_correct": int((labels[e, validation] == y[validation]).sum()),
             "train_accuracy": float(train_accuracy[e]),
             "validation_accuracy": float(validation_accuracy[e])}
            for e in (0, 15, 300)
        ],
        "note": "Replay of the supplied states, not intermediate sklearn LogisticRegression fits.",
    }
