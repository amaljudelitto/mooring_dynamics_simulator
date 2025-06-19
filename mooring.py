import numpy as np

def catenary_force(H, W, L, x):
    """
    Calculate vertical (V) and horizontal (H) force components
    based on catenary theory for mooring lines.
    """
    if abs(x) >= L:
        return H, 0  # Fully stretched line
    z = (1/W) * np.arccosh((W*x)/H + 1)
    V = W * z
    return H, V

def restoring_force_k(mass, gravity, tension):
    return mass * gravity - tension
