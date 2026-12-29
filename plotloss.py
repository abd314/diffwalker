"""Plot the training loss trajectory and save it as an image."""

from base64 import b64encode
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Render off-screen so training never blocks on a window.
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
LOSS_PLOT_PATH = HERE / "loss.png"


def plot_loss(losses, path=LOSS_PLOT_PATH):
    """Save a plot of the loss over optimization steps."""
    if not losses:
        raise ValueError("losses must contain at least one value")

    path = Path(path)
    steps = list(range(len(losses)))

    best_so_far = []
    running_best = float("inf")
    for value in losses:
        running_best = min(running_best, value)
        best_so_far.append(running_best)

    best_step = min(steps, key=lambda s: losses[s])
    best_loss = losses[best_step]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(steps, losses, marker="o", markersize=3.5, linewidth=1.5,
            color="#2563eb", label="Step loss")
    ax.plot(steps, best_so_far, linestyle="--", linewidth=1.5,
            color="#16a34a", label="Best so far")
    ax.scatter([best_step], [best_loss], color="#dc2626", zorder=5, s=55,
               label=f"Best (step {best_step}: {best_loss:.4f})")

    if max(losses) >= -0.02:
        ax.axhline(0.0, color="#9ca3af", linewidth=0.8, linestyle=":")
    ax.set_title("Training Loss Trajectory")
    ax.set_xlabel("Optimization step")
    ax.set_ylabel("Loss (-final x of object 0)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def show_loss(path=LOSS_PLOT_PATH):
    """Show the loss plot inside a notebook. Put this on the last line of a cell."""
    from IPython.display import HTML  # only needed in a notebook

    data_url = "data:image/png;base64," + b64encode(Path(path).read_bytes()).decode()
    return HTML(f'<img width=720 src="{data_url}">')
