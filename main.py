import numpy as np
import matplotlib.pyplot as plt

# Simulation parameters
NUM_BODIES = 2
TIMESTEPS = 100
GRAVITATIONAL_CONSTANT = 1.0
TIME_STEP_SIZE = 0.1

# Initial conditions (synthetic data)
masses = np.array([1.0, 0.5])
positions = np.array([[0.0, 0.0], [2.0, 1.0]])
velocities = np.array([[0.0, 0.0], [-0.5, 0.5]])

# Store trajectory data
trajectory = np.zeros((TIMESTEPS, NUM_BODIES, 2))
trajectory[0] = positions

def calculate_gravitational_force(position1, position2, mass1, mass2):
    """Calculates the gravitational force between two bodies."""
    distance_vector = position2 - position1
    distance = np.linalg.norm(distance_vector)
    force_magnitude = GRAVITATIONAL_CONSTANT * mass1 * mass2 / distance**2
    force_direction = distance_vector / distance
    return force_magnitude * force_direction

def update_positions_and_velocities(positions, velocities, masses, time_step_size):
    """Updates the positions and velocities of the bodies based on gravitational forces."""
    num_bodies = len(masses)
    forces = np.zeros((num_bodies, 2))

    for i in range(num_bodies):
        for j in range(num_bodies):
            if i != j:
                forces[i] += calculate_gravitational_force(positions[i], positions[j], masses[i], masses[j])

    new_velocities = velocities + (forces / masses[:, np.newaxis]) * time_step_size
    new_positions = positions + new_velocities * time_step_size

    return new_positions, new_velocities

# Simulation loop
for t in range(1, TIMESTEPS):
    positions, velocities = update_positions_and_velocities(positions, velocities, masses, TIME_STEP_SIZE)
    trajectory[t] = positions

# Plotting the trajectories
plt.figure(figsize=(8, 6))
for i in range(NUM_BODIES):
    x = trajectory[:, i, 0]
    y = trajectory[:, i, 1]
    plt.plot(x, y, label=f"Body {i+1}")

plt.xlabel("X Position")
plt.ylabel("Y Position")
plt.title("Celestial Body Collision Simulation")
plt.legend()
plt.grid(True)
plt.show()