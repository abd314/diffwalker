"""The robot's brain: a small neural network.

    sensors --weights_sh--> hidden neurons (+ bias_h) --weights_hm--> motors

The sensors, in the order they appear in weights_sh:

    sine waves        N_SIN_WAVES   a steady rhythm, like a central pattern generator (CPG)
    object sensors    4 per object  where each part of the body is
    goal sensors      2             how far the center is from the goal
"""

import math

import numpy as np
import taichi as ti

from config import (DT, LEARNING_RATE, N_HIDDEN_NEURONS, N_SIN_WAVES,
                    SENSOR_SCALE, SIN_WAVE_SPEED)
from fields import (N_SENSORS, actuation, bias_h, center, goal, hidden,
                    positions, weights_hm, weights_sh)
from robot import N_OBJECTS, N_SPRINGS

# The four sensors each object has.
OFFSET_X, OFFSET_Y, POSITION_X, POSITION_Y = range(4)

# The two goal sensors come last.
GOAL_X = N_SIN_WAVES + 4 * N_OBJECTS
GOAL_Y = GOAL_X + 1

# Everything that training changes.
PARAMETERS = (weights_sh, bias_h, weights_hm)


@ti.func
def object_sensor(object_index, kind):
    """Column of weights_sh that holds one sensor of one object."""
    return N_SIN_WAVES + 4 * object_index + kind


def initialize_brain():
    """Give the brain random weights and biases."""
    # Small values keep tanh away from its flat ends, where learning is slow.
    for i in range(N_HIDDEN_NEURONS):
        for j in range(N_SENSORS):
            weights_sh[i, j] = np.random.uniform(-0.1, 0.1)

    for i in range(N_HIDDEN_NEURONS):
        bias_h[i] = np.random.uniform(-1, 1)

    for i in range(N_SPRINGS):
        for j in range(N_HIDDEN_NEURONS):
            weights_hm[i, j] = np.random.uniform(-0.1, 0.1)


@ti.kernel
def sensors_to_hidden(time_step: ti.i32):
    """Compute every hidden neuron from the sensors."""
    for i in range(N_HIDDEN_NEURONS):
        activation = 0.0

        # Sine waves. Each has a different phase, spread evenly over 0 to 2*pi.
        # Multiplying by DT ties their speed to simulated time.
        for j in ti.static(range(N_SIN_WAVES)):
            activation += weights_sh[i, j] * ti.sin(
                SIN_WAVE_SPEED * time_step * DT + 2 * math.pi / N_SIN_WAVES * j)

        # Object sensors: position relative to the robot's center, then absolute.
        # They read the previous step because this step's positions are not
        # computed until simulate_objects() runs, after the brain.
        for j in ti.static(range(N_OBJECTS)):
            position = positions[time_step - 1, j]
            offset = position - center[time_step]
            activation += SENSOR_SCALE * weights_sh[i, object_sensor(j, OFFSET_X)] * offset[0]
            activation += SENSOR_SCALE * weights_sh[i, object_sensor(j, OFFSET_Y)] * offset[1]
            activation += SENSOR_SCALE * weights_sh[i, object_sensor(j, POSITION_X)] * position[0]
            activation += SENSOR_SCALE * weights_sh[i, object_sensor(j, POSITION_Y)] * position[1]

        # Goal sensors: horizontal, then vertical distance to the goal.
        activation += SENSOR_SCALE * weights_sh[i, GOAL_X] * (goal[None][0] - center[time_step][0])
        activation += SENSOR_SCALE * weights_sh[i, GOAL_Y] * (goal[None][1] - center[time_step][1])

        # Stored for every time step so gradients can flow back through it.
        hidden[time_step, i] = ti.tanh(activation + bias_h[i])


@ti.kernel
def hidden_to_motors(time_step: ti.i32):
    """Compute the motor signal of every spring from the hidden neurons."""
    for i in range(N_SPRINGS):
        activation = 0.0
        for j in ti.static(range(N_HIDDEN_NEURONS)):
            activation += weights_hm[i, j] * hidden[time_step, j]
        actuation[time_step, i] = ti.tanh(activation)


def copy_brain():
    """Return a copy of every weight and bias."""
    return [parameter.to_numpy() for parameter in PARAMETERS]


def load_brain(saved_brain):
    """Put back weights and biases saved by copy_brain()."""
    for parameter, values in zip(PARAMETERS, saved_brain):
        parameter.from_numpy(values)


def tune_brain():
    """Gradient descent: nudge every weight and bias in the direction that lowers the loss."""
    for parameter in PARAMETERS:
        parameter.from_numpy(
            parameter.to_numpy() - LEARNING_RATE * parameter.grad.to_numpy())
