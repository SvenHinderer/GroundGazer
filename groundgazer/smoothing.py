"""Sliding-window polynomial smoothing."""
import numpy as np


def sensor_trajectory(x, y, theta, offset):
    """Smoothed position of a sensor mounted `offset` cm behind the crosshair, and the smoothed heading [rad]."""
    theta = smooth(theta)
    return smooth(x - offset * np.cos(theta)), smooth(y - offset * np.sin(theta)), theta


def smooth(values, window=20, degree=5):
    """Polynomial fits in windows with 50% overlap, averaged where two windows overlap."""
    total, count = np.zeros(len(values)), np.zeros(len(values))
    for start in range(0, len(values), window // 2):
        part = slice(start, start + window)
        k = np.arange(len(values[part]))
        total[part] += np.polyval(np.polyfit(k, values[part], min(degree, len(k) - 1)), k)
        count[part] += 1
    return total / count
