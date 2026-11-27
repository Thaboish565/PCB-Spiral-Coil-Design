import numpy as np

def compute_spiral(inner_radius, outer_radius, trace_width, spacing, turns, points_per_turn=200):
    """
    Computes (x, y) coordinates of an Archimedean spiral.

    """
    pitch = trace_width + spacing          # distance between turn centres
    theta_max = turns * 2 * np.pi         # total angle swept

    # Linspace gives us evenly spaced angles from 0 to theta_max
    theta = np.linspace(0, theta_max, int(turns * points_per_turn))

    # Archimedean spiral: r grows linearly with angle
    r = inner_radius + (pitch * theta / (2 * np.pi))

    # Convert polar → cartesian
    x = r * np.cos(theta)
    y = r * np.sin(theta)

    # Actual outer radius this spiral reaches
    actual_outer = inner_radius + pitch * turns

    return x, y, actual_outer


def compute_trace_length(inner_radius, pitch, turns):
    """
    Estimates total copper trace length using average radius per turn.
    Formula: sum of circumferences at each turn's average radius.
    """
    total = 0.0
    for i in range(turns):
        avg_r = inner_radius + pitch * (i + 0.5)
        total += 2 * np.pi * avg_r
    return total  # mm