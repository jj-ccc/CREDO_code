"""CPU smoke tests for waveform inputs, with no external data or models."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from credo import clean_file


def pulses(length=216000, channels=2, period=128):
    t = np.arange(length)[:, None]
    phase = t % period - period // 2
    beats = np.exp(-0.5 * (phase / 3.0) ** 2)
    # Long quiet and noisy intervals exercise the spectral covariance step.
    scale = np.where((t // 54000) % 2, 0.002, 0.0002)
    noise = np.random.default_rng(17).normal(size=(length, channels))
    return beats + scale * noise


class PulseTests(unittest.TestCase):
    def check_waveform(self, x, **options):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dirty.npy"
            np.save(path, x)
            values, flags, _ = clean_file(path, Path(tmp) / "fit", **options)
            self.assertEqual(values.shape, x.shape)
            self.assertEqual(flags.shape, x.shape)
            self.assertTrue(np.isfinite(values).all())

    def test_short_record(self):
        self.check_waveform(pulses(length=2048))

    def test_one_channel(self):
        self.check_waveform(pulses(channels=1))

    def test_three_channels(self):
        self.check_waveform(pulses(channels=3))

    def test_gap(self):
        x = pulses()
        x[3200:3250, 0] = np.nan
        self.check_waveform(x)

    def test_two_channels(self):
        self.check_waveform(pulses())

    def test_another_rate(self):
        self.check_waveform(pulses(period=96), fs=250)
