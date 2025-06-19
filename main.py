import numpy as np
import matplotlib.pyplot as plt
from mooring import catenary_force

# Mooring system properties
L = 100       # mooring line length (m)
W = 0.5       # line weight per unit length (kN/m)
H = 20        # horizontal component of tension (kN)
mass = 200e3  # vessel mass (kg)
g = 9.81      # gravity

# Simulation setup
time = np.linspace(0, 60, 600)  # 60 seconds
wave_excursion = 5 * np.sin(2 * np.pi * time / 15)  # sinusoidal wave surge

x_displacements = []
H_forces = []
V_forces = []

for x in wave_excursion:
    Hx, Vx = catenary_force(H, W, L, abs(x))
    x_displacements.append(x)
    H_forces.append(Hx)
    V_forces.append(Vx)

# Plot vessel surge and mooring force
plt.figure(figsize=(10, 5))
plt.subplot(2, 1, 1)
plt.plot(time, x_displacements, label="Surge (m)")
plt.title("Vessel Surge Due to Waves")
plt.ylabel("Displacement (m)")
plt.grid()

plt.subplot(2, 1, 2)
plt.plot(time, H_forces, label="Horizontal Force (kN)")
plt.plot(time, V_forces, label="Vertical Force (kN)", linestyle="--")
plt.xlabel("Time (s)")
plt.ylabel("Force (kN)")
plt.title("Mooring Line Forces Over Time")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()
