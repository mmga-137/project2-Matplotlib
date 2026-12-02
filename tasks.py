"""Matplotlib drawing functions for Tasks 1-4; models are fitted in main.py."""
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.patches import Patch

CLASS_NAMES = ("setosa", "versicolor", "virginica")
CLASS_COLORS = ("#3478b8", "#df8233", "#208b78")
REGION_COLORS = ("#dbe9f6", "#fbe6cf", "#d8eee7")
CLASS_MARKERS = ("o", "s", "^")
REGION_CMAP = ListedColormap(REGION_COLORS)
CLASS_NORM = BoundaryNorm(np.arange(-0.5, 3.5), 3)
PROBABILITY_NORM = Normalize(0.0, 1.0)


def set_plot_style():
    """Shared sizes and colors make models and epochs easier to compare."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.labelsize": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#74818c",
        "axes.labelcolor": "#263640", "text.color": "#263640",
        "xtick.color": "#52616b", "ytick.color": "#52616b",
        "legend.framealpha": 0.95, "legend.fontsize": 8,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def _axes_2d(ax, xx, yy):
    ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)",
           xlim=(float(xx.min()), float(xx.max())),
           ylim=(float(yy.min()), float(yy.max())))


def _observations(ax, X, y, three_dimensional=False):
    for class_id in np.unique(y):
        class_id = int(class_id)
        points = X[y == class_id]
        coordinates = points.T if three_dimensional else points[:, :2].T
        # Hollow, larger markers separate measured flowers from synthetic probes.
        style = ({"facecolors": "none", "edgecolors": CLASS_COLORS[class_id],
                  "s": 38, "linewidths": 1.25, "depthshade": False}
                 if three_dimensional else
                 {"c": CLASS_COLORS[class_id], "edgecolors": "white",
                  "s": 30, "linewidths": 0.55, "alpha": 0.9})
        ax.scatter(*coordinates, marker=CLASS_MARKERS[class_id],
                   label=CLASS_NAMES[class_id], **style)


def plot_regions(ax, xx, yy, region, X, y):
    """Task 1 / A: predicted class background, measured flower foreground."""
    if xx.shape != yy.shape or region.shape != xx.shape:
        raise ValueError("xx, yy and region must have the same 2D shape")
    if not np.isin(region, (0, 1, 2)).all():
        raise ValueError("region must contain Iris class IDs 0, 1 or 2")
    background = ax.contourf(xx, yy, region, levels=np.arange(-0.5, 3.5),
                             cmap=REGION_CMAP, norm=CLASS_NORM, zorder=0)
    _observations(ax, X, y)
    _axes_2d(ax, xx, yy)
    ax.set_title("Predicted regions and observed species", pad=10)
    ax.legend(title="Observed species", loc="upper left", title_fontsize=8)
    return background


def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Task 1 / B: each model class has its own panel and a common 0-1 scale."""
    axes = np.asarray(axes).ravel()
    if probabilities.shape != (*xx.shape, len(class_names)):
        raise ValueError("probability columns must match grid shape and class_names")
    if len(axes) != len(class_names):
        raise ValueError("provide one Axes for each probability column")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("probabilities must be finite values between 0 and 1")
    artists = []
    for column, (ax, name) in enumerate(zip(axes, class_names)):
        mappable = ax.contourf(xx, yy, probabilities[..., column],
                             levels=np.linspace(0, 1, 21), cmap="viridis",
                             norm=PROBABILITY_NORM)
        ax.figure.colorbar(mappable, ax=ax, label=f"P({name})",
                          ticks=(0, 0.25, 0.5, 0.75, 1), shrink=0.88, pad=0.02)
        _axes_2d(ax, xx, yy)
        ax.set_title(f"P({name})", pad=10)
        artists.append(mappable)
    return artists


def boundary_mesh(model, X, resolution=35):
    """Solve w.x+b=0; choose the largest coefficient to avoid a small divisor."""
    weights = np.asarray(model.coef_[0], dtype=float)
    if weights.shape != (3,) or len(model.classes_) != 2:
        raise ValueError("the boundary needs a binary linear model with three features")
    dependent = int(np.argmax(np.abs(weights)))
    if abs(weights[dependent]) < 1e-12:
        raise ValueError("a zero coefficient vector does not define a decision plane")
    free = [i for i in range(3) if i != dependent]
    low, high = X.min(axis=0) - 0.15, X.max(axis=0) + 0.15
    a, b = np.meshgrid(*(np.linspace(low[i], high[i], resolution) for i in free))
    coordinates = [None, None, None]
    coordinates[free[0]], coordinates[free[1]] = a, b
    coordinates[dependent] = -(weights[free[0]] * a + weights[free[1]] * b
                               + model.intercept_[0]) / weights[dependent]
    return tuple(coordinates)


def _axes_3d(ax, X):
    low, high = X.min(axis=0) - 0.15, X.max(axis=0) + 0.15
    ax.set(xlabel="Sepal width (cm)", ylabel="Petal length (cm)",
           zlabel="Petal width (cm)", xlim=(low[0], high[0]),
           ylim=(low[1], high[1]), zlim=(low[2], high[2]))
    ax.view_init(elev=23, azim=-57)
    ax.set_box_aspect((1.1, 1.4, 1))
    ax.tick_params(labelsize=8, pad=1)


def plot_boundary_3d(ax, model, X, y):
    """Task 2 / C: the binary logistic model's equal-probability plane."""
    coordinates = boundary_mesh(model, X)
    surface = ax.plot_surface(*coordinates, color="#8b969e", alpha=0.25,
                              linewidth=0, shade=False)
    _observations(ax, X, y, three_dimensional=True)
    _axes_3d(ax, X)
    ax.set_title("Binary logistic model: P(virginica) = 0.5", pad=12)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor="#8b969e", alpha=0.4))
    labels.append("P(virginica) = 0.5 plane")
    ax.legend(handles, labels, loc="upper left", fontsize=8)
    return surface


def probability_probes(model, X):
    low, high = X.min(axis=0) - 0.1, X.max(axis=0) + 0.1
    coordinates = np.meshgrid(*(np.linspace(low[i], high[i], n)
                                for i, n in enumerate((11, 15, 11))), indexing="ij")
    probes = np.column_stack([values.ravel() for values in coordinates])
    matches = np.flatnonzero(np.asarray(model.classes_) == 2)
    if len(matches) != 1:
        raise ValueError("model.classes_ must contain virginica (class 2)")
    probabilities = model.predict_proba(probes)[:, matches[0]]
    return probes, probabilities


def plot_probability_3d(ax, model, X, y):
    """Task 3 / D: color synthetic probe coordinates by P(virginica)."""
    probes, probabilities = probability_probes(model, X)
    points = ax.scatter(*probes.T, c=probabilities, cmap="viridis",
                        norm=PROBABILITY_NORM, marker=".", s=10,
                        alpha=0.30, linewidths=0, depthshade=False)
    _observations(ax, X, y, three_dimensional=True)
    _axes_3d(ax, X)
    ax.set_title("P(virginica) on a synthetic 3D probe grid", pad=12)
    ax.legend(title="Measured flowers (outlines)", title_fontsize=8,
              loc="upper left", fontsize=8)
    # The probes use transparency for depth; keep the colorbar itself opaque.
    ax.figure.colorbar(ScalarMappable(norm=PROBABILITY_NORM, cmap="viridis"),
                      ax=ax, label="P(virginica)",
                      ticks=(0, 0.25, 0.5, 0.75, 1), shrink=0.70, pad=0.12)
    return points


def draw_frame(ax, state, grid, shape, X, y):
    """Task 4: replay (W,b), using a grid with raw meshes and standardized rows.

    grid is a dictionary with xx, yy and standardized keys. X stays in cm.
    """
    weights, biases = state
    if tuple(shape) != grid["xx"].shape or grid["yy"].shape != tuple(shape):
        raise ValueError("shape must match both raw coordinate meshes")
    scores = grid["standardized"] @ weights + biases
    labels = scores.argmax(axis=1).reshape(shape)
    return plot_regions(ax, grid["xx"], grid["yy"], labels, X, y)
