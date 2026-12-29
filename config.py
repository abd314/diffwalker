"""All the settings of the simulation, the brain and the training, in one place."""

# --- Simulation ---
MAX_STEPS = 450        # number of time steps in one simulation
DT = 0.01              # seconds of simulated time per step

# --- Physics ---
GRAVITY = -9.8
DAMPING = 0.08 #0.1          # fraction of its velocity an object loses every step
STIFFNESS = 700.0 #1000.0     # how strongly a spring pulls back to its resting length
FORCE_SCALE = 5.0      # extra multiplier on the force springs apply to objects
GROUND_HEIGHT = 0.1
MOTOR_RANGE = 0.025     # the most a motor can lengthen or shorten its spring

# --- Brain ---
N_HIDDEN_NEURONS = 24 #32  # arbitrary
N_SIN_WAVES = 15       # arbitrary
SIN_WAVE_SPEED = 12    # how fast the sine waves oscillate
SENSOR_SCALE = 0.08 #0.1     # shrinks position and goal sensors relative to the sine waves

# --- Training ---
LEARNING_RATE = 1.5
N_OPTIMIZATION_STEPS = 60
GOAL = [0.9, 0.2]
