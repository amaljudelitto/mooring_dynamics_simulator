import numpy as np
import matplotlib.pyplot as plt
from mooring import solve_catenary

# Mooring line properties
L = 150.0       # total mooring line length (m)
h = 30.0        # water depth / fairlead height (m)
w = 1000.0      # submerged weight per unit length (N/m = 1.0 kN/m)
X0 = 140.0      # equilibrium horizontal distance from anchor to fairlead (m)

# Vessel hydrodynamic properties (1-DOF surge)
mass = 200e3            # vessel mass (kg)
added_mass = 0.15 * mass  # surge added mass A11 (kg)
M_eff = mass + added_mass
damping = 25e3          # linear hydrodynamic damping B (N*s/m)

# Environmental forcing
H0, _, _ = solve_catenary(X0, L, h, w)  # initial pretension balanced by mean drift
F_mean = H0             # steady current / mean wave drift force (N)
F_wave_amp = 40e3       # sinusoidal wave surge force amplitude (N)
T_wave = 15.0           # wave period (s)
omega = 2.0 * np.pi / T_wave

# Time-domain simulation (RK4 integration)
dt = 0.05
time = np.arange(0.0, 60.0 + dt, dt)
x = 0.0   # initial surge displacement (m)
v = 0.0   # initial surge velocity (m/s)

x_hist, H_hist, V_hist, T_hist = [], [], [], []


def acceleration(t, x_curr, v_curr):
    H_curr, _, _ = solve_catenary(X0 + x_curr, L, h, w)
    F_wave = F_wave_amp * np.sin(omega * t)
    F_net = F_mean + F_wave - H_curr - damping * v_curr
    return F_net / M_eff


for t in time:
    H, V, T = solve_catenary(X0 + x, L, h, w)
    x_hist.append(x)
    H_hist.append(H / 1000.0)  # convert N to kN
    V_hist.append(V / 1000.0)
    T_hist.append(T / 1000.0)

    # 4th-order Runge-Kutta (RK4) step
    k1_x, k1_v = v, acceleration(t, x, v)
    k2_x, k2_v = v + 0.5 * dt * k1_v, acceleration(t + 0.5 * dt, x + 0.5 * dt * k1_x, v + 0.5 * dt * k1_v)
    k3_x, k3_v = v + 0.5 * dt * k2_v, acceleration(t + 0.5 * dt, x + 0.5 * dt * k2_x, v + 0.5 * dt * k2_v)
    k4_x, k4_v = v + dt * k3_v, acceleration(t + dt, x + dt * k3_x, v + dt * k3_v)

    x += (dt / 6.0) * (k1_x + 2 * k2_x + 2 * k3_x + k4_x)
    v += (dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)

# Plot dynamic surge and mooring line tensions
plt.figure(figsize=(10, 6))

plt.subplot(2, 1, 1)
plt.plot(time, x_hist, color="tab:blue", linewidth=1.8, label="Dynamic Surge x(t)")
plt.axhline(0, color="gray", linestyle=":", linewidth=1)
plt.title("Dynamic Vessel Surge Response Under Wave Forcing")
plt.ylabel("Surge Displacement (m)")
plt.legend()
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(time, H_hist, label="Horizontal Force H (kN)", linewidth=1.8)
plt.plot(time, V_hist, label="Vertical Force V (kN)", linestyle="--")
plt.plot(time, T_hist, label="Total Tension T (kN)", linestyle="-.")
plt.xlabel("Time (s)")
plt.ylabel("Force (kN)")
plt.title("Time-Varying Catenary Mooring Line Tensions")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
