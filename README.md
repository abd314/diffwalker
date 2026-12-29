# DiffWalker

A square robot made of springs learns to move right. The simulator is
differentiable (written in [Taichi](https://www.taichi-lang.org/)), so training
can work out exactly how each brain weight affected the result.

## Run it

Needs `uv` (for Python 3.12, since Taichi does not publish wheels for Python 3.14+) and `ffmpeg`.

First-time setup:

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
```

Run training:

```bash
source .venv/bin/activate
python train.py
```

This writes frames to `frames/` (before training and for the best robot found), joins
them into `movie.mp4`, and saves the training loss curve to `loss.png`.

**In Colab:** upload this folder, then run

```
%cd evobot
!pip install -r requirements.txt
!python train.py
```

and show the movie in a new cell:

```python
from render import show_movie
show_movie()
```

## What is where

| File | What it does | Change it to... |
|---|---|---|
| `config.py` | All the settings | tune physics, brain size or training |
| `robot.py` | Objects and springs of the body | design a different robot |
| `fields.py` | Taichi memory shared by everything | store something new |
| `brain.py` | Neural network: sensors, motors, learning step | add a sensor |
| `physics.py` | Springs, gravity, ground, one time step | change how the world works |
| `render.py` | Pictures and movie | change how it looks |
| `plotloss.py` | Loss trajectory plot (`loss.png`) | change how training loss is plotted |
| `train.py` | Loss and training loop | change what the robot learns to do |

Imports only go one way:
`config -> robot -> fields -> brain -> physics -> train`, with `render` and `plotloss` used by `train`.

## One time step

`step_one(t)` in `physics.py`:

```
positions[t-1] --> calculate_center --> sensors_to_hidden --> hidden_to_motors
      |                 center[t]           hidden[t]           actuation[t]
      |                                                              |
      +------------------> simulate_springs <------------------------+
      |                         | spring forces
      +------------------> simulate_objects --> positions[t]
```

`positions[t]` is written last, so everything before it must read `t-1`.

## One training step

1. `run_simulation()` runs 300 steps while Taichi's `Tape` records them.
2. The loss is minus the final x position of object 0, so further right is better.
3. The `Tape` goes backward and fills in a gradient for every weight.
4. `tune_brain()` moves each weight a little against its gradient.

This repeats 20 times. A step can make the robot worse, so `main()` remembers the best
brain and uses it for the movie. Each run starts from random weights, so results vary:
if the robot barely moves, run it again.

See [CODE_REVIEW.md](CODE_REVIEW.md) for the bugs that were found and fixed.

