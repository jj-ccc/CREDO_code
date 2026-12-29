"""Detect a sustained common inflation of signal level and local slope in a candidate."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from credo.proposals.repair import spread


def smooth(z, width):
    return uniform_filter1d(z, width, axis=0)


def statistics(y, width=35):
    m = np.median(y, 0)
    scale = spread(y)
    u = (y - m) / scale
    speed = abs(np.diff(u, axis=0, prepend=u[:1])).clip(0, 4)
    motion = smooth(speed, width)
    power = np.sqrt(np.maximum(smooth(u * u, width), 0))

    def background(z):
        # Exclude the central neighbourhood to avoid absorbing the burst itself.
        j = width * 22 + 1
        k = width * 4 + 1
        q = np.quantile(z, 0.74, axis=0).clip(1e-7)
        crop = np.minimum(2.2 * q, z)
        return ((j * smooth(crop, j) - k * smooth(crop, k)) / (j - k)).clip(0.35 * q)

    gain = motion / background(motion).clip(0.045)
    excursion = power / np.maximum(1.0, background(power))
    return m, power, gain, excursion


def adjust(y, stats, threshold=3.0, speed=1.7, mix=0.9):
    m, power, velocity, ratio = stats
    combined = np.maximum(0.0, ratio * velocity) ** 0.5
    prob = (
        np.clip((power - threshold) * 1.5, 0, 1)
        * np.clip((velocity - speed) * 1.7, 0, 1)
        * np.clip((combined - 1.55) * 2.0, 0, 1)
    )
    weight = mix * prob * (1.0 - 1.0 / np.clip(velocity, 1.0, 3.5))
    return y - weight * (y - m)
