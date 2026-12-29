"""CREDO seeds (spec 'Random seeds'): seed = int(sha256(f"{run_id}:{module}:{round}")) % 2**32; numpy, torch and Python
random are reset from it at every module entry."""

import hashlib
import random

import numpy as np


def seed_of(run_id, module, rnd=0):
    return int(hashlib.sha256(f"{run_id}:{module}:{rnd}".encode()).hexdigest(), 16) % 2**32


def reset(run_id, module, rnd=0):
    """reset numpy / torch / random; returns (seed, np.random.Generator)"""
    s = seed_of(run_id, module, rnd)
    random.seed(s)
    np.random.seed(s)
    try:
        import torch

        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
    except ImportError:
        pass
    return s, np.random.default_rng(s)
