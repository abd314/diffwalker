"""Every Taichi field: the memory shared by the brain, physics, drawing and training.

These live together because Taichi is strict about order: ti.init() comes before
any field is created, and all fields are placed before any of them is used.

Values are stored for every time step, not just the latest one, because Taichi
needs the whole history to work out gradients backward through time.
"""

import taichi as ti

from config import MAX_STEPS, N_HIDDEN_NEURONS, N_SIN_WAVES
from robot import N_OBJECTS, N_SPRINGS

ti.init(default_fp=ti.f32)

# The brain's inputs: the sine waves, 4 sensors per object, and 2 goal sensors.
N_SENSORS = N_SIN_WAVES + 4 * N_OBJECTS + 2


def scalar():
    return ti.field(ti.f32)


def vec2():
    return ti.Vector.field(2, dtype=ti.f32)


# --- Objects ---
positions = vec2()                # [time step, object]
velocities = vec2()               # [time step, object]
center = vec2()                   # [time step]: average position of the objects
goal = vec2()                     # a single point

# --- Springs ---
spring_anchor_a = ti.field(ti.i32)  # [spring]: first object it joins
spring_anchor_b = ti.field(ti.i32)  # [spring]: second object it joins
spring_rest_length = scalar()     # [spring]
spring_has_motor = scalar()       # [spring]: 1 if motorized, else 0
spring_restoring_forces = vec2()  # [time step, spring]
spring_forces_on_objects = vec2() # [time step, object]

# --- Brain ---
weights_sh = scalar()             # [hidden neuron, sensor]
bias_h = scalar()                 # [hidden neuron]
weights_hm = scalar()             # [spring, hidden neuron]
hidden = scalar()                 # [time step, hidden neuron]
actuation = scalar()              # [time step, spring]: motor signal in [-1, 1]

# --- Memory layout ---
ti.root.dense(ti.i, MAX_STEPS).dense(ti.j, N_OBJECTS).place(positions, velocities)
ti.root.dense(ti.i, MAX_STEPS).place(center)
ti.root.place(goal)

ti.root.dense(ti.i, N_SPRINGS).place(
    spring_anchor_a, spring_anchor_b, spring_rest_length, spring_has_motor)
ti.root.dense(ti.i, MAX_STEPS).dense(ti.j, N_SPRINGS).place(spring_restoring_forces)
ti.root.dense(ti.i, MAX_STEPS).dense(ti.j, N_SPRINGS).place(spring_forces_on_objects)

ti.root.dense(ti.ij, (N_HIDDEN_NEURONS, N_SENSORS)).place(weights_sh)
ti.root.dense(ti.i, N_HIDDEN_NEURONS).place(bias_h)
ti.root.dense(ti.ij, (N_SPRINGS, N_HIDDEN_NEURONS)).place(weights_hm)
ti.root.dense(ti.ij, (MAX_STEPS, N_HIDDEN_NEURONS)).place(hidden)
ti.root.dense(ti.ij, (MAX_STEPS, N_SPRINGS)).place(actuation)

# How badly the robot did. Training tries to make this as small as possible.
loss = ti.field(ti.f32, shape=(), needs_grad=True)

# Give every float field above a matching .grad field.
ti.root.lazy_grad()
