"""Teach the robot to walk. Start here: python train.py"""

import taichi as ti

from brain import copy_brain, initialize_brain, load_brain, tune_brain
from config import MAX_STEPS, N_OPTIMIZATION_STEPS
from fields import loss, positions
from physics import initialize_simulation, simulate
from plotloss import LOSS_PLOT_PATH, plot_loss
from render import MOVIE_PATH, clear_frames, draw, make_movie


@ti.kernel
def compute_loss():
    """The further right object 0 ends up, the lower (better) the loss."""
    loss[None] -= positions[MAX_STEPS - 1, 0][0]


def run_simulation():
    """Simulate once, work out how each weight affected the loss, and return the loss."""
    initialize_simulation()

    # The Tape records the kernels called inside it. On exit it replays them
    # backward to fill in the .grad fields.
    with ti.ad.Tape(loss):
        simulate()
        compute_loss()

    print(loss[None])
    return loss[None]


def main():
    initialize_brain()
    best_loss = float("inf")
    best_brain = copy_brain()
    losses = []

    # One extra run at the end, so the last tuned brain gets tried too.
    for optimization_step in range(N_OPTIMIZATION_STEPS + 1):
        current_loss = run_simulation()
        losses.append(float(current_loss))

        # Tuning can make the robot worse, so remember the best brain so far.
        if current_loss < best_loss:
            best_loss = current_loss
            best_brain = copy_brain()

        if optimization_step == 0:
            clear_frames()
            draw(0)  # the untrained robot
        if optimization_step < N_OPTIMIZATION_STEPS:
            tune_brain()

    print("Best brain:")
    load_brain(best_brain)
    run_simulation()
    draw(MAX_STEPS)  # the best robot found

    make_movie()
    print("Movie saved to", MOVIE_PATH)

    plot_loss(losses)
    print("Loss plot saved to", LOSS_PLOT_PATH)


if __name__ == "__main__":
    main()
