"""The simulated world: springs, gravity, the ground, and moving through time."""

import taichi as ti

from brain import hidden_to_motors, sensors_to_hidden
from config import (DAMPING, DT, FORCE_SCALE, GOAL, GRAVITY, GROUND_HEIGHT,
                    MAX_STEPS, MOTOR_RANGE, STIFFNESS)
from fields import (actuation, center, goal, hidden, positions, spring_anchor_a,
                    spring_anchor_b, spring_forces_on_objects, spring_has_motor,
                    spring_rest_length, spring_restoring_forces, velocities)
from robot import N_OBJECTS, N_SPRINGS, OBJECT_POSITIONS, SPRINGS


def initialize_simulation():
    """Clear the previous run and put the robot back at the start."""
    for field in (positions, velocities, spring_restoring_forces, hidden, actuation):
        field.fill(0.0)

    for i in range(N_OBJECTS):
        positions[0, i] = OBJECT_POSITIONS[i]
        velocities[0, i] = [0, -0.1]

    for i, (a, b, rest_length, has_motor) in enumerate(SPRINGS):
        spring_anchor_a[i] = a
        spring_anchor_b[i] = b
        spring_rest_length[i] = rest_length
        spring_has_motor[i] = has_motor

    goal[None] = GOAL


@ti.kernel
def calculate_center(time_step: ti.i32):
    """Find the average position of the robot's objects.

    Like the sensors that use it, this reads the previous step: the current
    step's positions do not exist yet.
    """
    for _ in range(1):  # a kernel needs an outer loop here for autodiff to work
        total = ti.Vector([0.0, 0.0])
        for i in range(N_OBJECTS):
            total += positions[time_step - 1, i]
        center[time_step] = total / N_OBJECTS


@ti.kernel
def simulate_springs(time_step: ti.i32):
    """Work out how hard each spring pushes or pulls on its two objects."""
    for i in range(N_SPRINGS):
        a = spring_anchor_a[i]
        b = spring_anchor_b[i]
        b_to_a = positions[time_step - 1, a] - positions[time_step - 1, b]
        length = b_to_a.norm()

        # A motor works like a piston inside the spring: it changes the length
        # the spring wants to be. Springs without a motor have has_motor = 0.
        resting_length = (spring_rest_length[i]
                          + MOTOR_RANGE * spring_has_motor[i] * actuation[time_step, i])

        # Positive when stretched, negative when squashed.
        stretch = length - resting_length
        force = (STIFFNESS * stretch / length) * b_to_a
        spring_restoring_forces[time_step, i] = force

        # Equal and opposite forces on the two ends.
        spring_forces_on_objects[time_step, a] += -FORCE_SCALE * force
        spring_forces_on_objects[time_step, b] += FORCE_SCALE * force


@ti.kernel
def simulate_objects(time_step: ti.i32):
    """Move every object forward by one time step."""
    for i in range(N_OBJECTS):
        old_position = positions[time_step - 1, i]
        total_force = ti.Vector([0.0, GRAVITY]) + spring_forces_on_objects[time_step, i]
        velocity = (1 - DAMPING) * velocities[time_step - 1, i] + DT * total_force

        # At or below the ground and still moving down: stop.
        if (old_position[1] <= GROUND_HEIGHT) and (velocity[1] < 0):
            velocity = ti.Vector([0.0, 0.0])

        positions[time_step, i] = old_position + DT * velocity
        velocities[time_step, i] = velocity


def step_one(time_step):
    """Advance the simulation by one time step: sense, think, push, move."""
    for i in range(N_OBJECTS):
        spring_forces_on_objects[time_step, i] = [0.0, 0.0]

    calculate_center(time_step)
    sensors_to_hidden(time_step)
    hidden_to_motors(time_step)
    simulate_springs(time_step)
    simulate_objects(time_step)


def simulate():
    """Run the whole simulation. Step 0 is the starting position."""
    for time_step in range(1, MAX_STEPS):
        step_one(time_step)
