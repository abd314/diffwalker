"""Drawing the simulation and turning the frames into a movie."""

import subprocess
from base64 import b64encode
from pathlib import Path

import taichi as ti

from config import GROUND_HEIGHT, MAX_STEPS
from fields import positions
from robot import N_OBJECTS, SPRINGS

HERE = Path(__file__).resolve().parent
FRAMES_DIR = HERE / "frames"
MOVIE_PATH = HERE / "movie.mp4"

BLACK = 0x0
WHITE = 0xFFFFFF


def clear_frames():
    """Delete frames left by an earlier run. Touches nothing but our own frames."""
    FRAMES_DIR.mkdir(exist_ok=True)
    for frame in FRAMES_DIR.glob("test*.png"):
        frame.unlink()


def draw(frame_offset):
    """Save one picture per time step, numbered from frame_offset."""
    FRAMES_DIR.mkdir(exist_ok=True)
    gui = ti.GUI("Robot", (512, 512), background_color=WHITE, show_gui=False)

    for time_step in range(MAX_STEPS):
        gui.line(begin=(0, GROUND_HEIGHT), end=(1, GROUND_HEIGHT), color=BLACK, radius=3)

        for i in range(N_OBJECTS):
            gui.circle(positions[time_step, i], color=BLACK, radius=7)

        # Motorized springs are drawn thicker.
        for a, b, _, has_motor in SPRINGS:
            gui.line(begin=positions[time_step, a], end=positions[time_step, b],
                     color=BLACK, radius=3 if has_motor else 1)

        gui.show(str(FRAMES_DIR / f"test{frame_offset + time_step}.png"))


def make_movie():
    """Join the saved frames into movie.mp4 (needs ffmpeg)."""
    MOVIE_PATH.unlink(missing_ok=True)
    subprocess.run(["ffmpeg", "-i", str(FRAMES_DIR / "test%d.png"), str(MOVIE_PATH)])


def show_movie():
    """Show the movie inside a notebook. Put this on the last line of a cell."""
    from IPython.display import HTML  # only needed in a notebook

    data_url = "data:video/mp4;base64," + b64encode(MOVIE_PATH.read_bytes()).decode()
    return HTML(f'<video width=720 controls><source src="{data_url}" type="video/mp4"></video>')
