r"""The robot's body: point objects joined by springs.

    1 ----- 3
    | \   / |
    |   X   |       
    | /   \ |
    0 ----- 2

    springs 0-1 and 0-2 contain a motor
"""


import math

from config import GROUND_HEIGHT

# Starting [x, y] position of each object.
OBJECT_POSITIONS = [
    [0.1, GROUND_HEIGHT + 0.1],      # object 0: bottom left
    [0.1, GROUND_HEIGHT + 2 * 0.1],  # object 1: top left
    [0.2, GROUND_HEIGHT + 0.1],      # object 2: bottom right
    [0.2, GROUND_HEIGHT + 2 * 0.1],  # object 3: top right
]

# Which two objects each spring joins, and whether it has a motor.
SPRING_LAYOUT = [
    # (object A, object B, has motor)
    (0, 1, False),
    (0, 2, True),
    (0, 3, False),
    (1, 3, False),
    (2, 3, True),
    (1, 2, True),
]


def make_spring(a, b, has_motor):
    """Return [object A, object B, resting length, 1 if motorized else 0]."""
    resting_length = math.dist(OBJECT_POSITIONS[a], OBJECT_POSITIONS[b])
    return [a, b, resting_length, int(has_motor)]


SPRINGS = [make_spring(*spring) for spring in SPRING_LAYOUT]

N_OBJECTS = len(OBJECT_POSITIONS)
N_SPRINGS = len(SPRINGS)
