import numpy as np


def catenary_horizontal_span(H, L, h, w):
    """
    Compute horizontal anchor-to-fairlead distance X for a given horizontal tension H,
    assuming part of the mooring line rests on the seabed.
    """
    a = H / w
    s = np.sqrt(h**2 + 2.0 * h * a)  # suspended line length
    x_suspended = a * np.arccosh(1.0 + h / a)
    x_grounded = L - s
    return x_grounded + x_suspended, s


def solve_catenary(X, L, h, w, EA=5e7):
    """
    Solve for horizontal (H), vertical (V), and total (T) fairlead tensions (in Newtons)
    given horizontal anchor-to-fairlead distance X (m).
    """
    # Fully slack limit (chain hanging vertically)
    if X <= (L - h):
        H = 1.0
        V = w * h
        return H, V, np.hypot(H, V)

    # Tension at which the entire line lifts off the seabed (s = L)
    a_lift = (L**2 - h**2) / (2.0 * h)
    H_lift = a_lift * w
    X_lift, _ = catenary_horizontal_span(H_lift, L, h, w)

    # Taut-line fallback (elastic stretch dominates once fully lifted)
    if X >= X_lift:
        H = H_lift + (EA / L) * (X - X_lift)
        V = w * L
        return H, V, np.hypot(H, V)

    # Bisection solver for exact catenary horizontal tension H
    H_low, H_high = 1.0, H_lift
    for _ in range(60):
        H_mid = 0.5 * (H_low + H_high)
        X_mid, _ = catenary_horizontal_span(H_mid, L, h, w)
        if X_mid < X:
            H_low = H_mid
        else:
            H_high = H_mid

    H = 0.5 * (H_low + H_high)
    _, s = catenary_horizontal_span(H, L, h, w)
    V = w * s
    T = np.hypot(H, V)
    return H, V, T
