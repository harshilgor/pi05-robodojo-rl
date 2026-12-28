"""Seeded simulation-only exploration. No changes to the frozen policy."""
import numpy as np


def perturb(commands, seed):
    base=np.asarray(commands,dtype=np.float32)
    if base.shape!=(50,14) or not np.isfinite(base).all():
        raise ValueError('Expected a finite 50x14 prediction')
    rng=np.random.default_rng(seed)
    # Zero displacement at both ends avoids extra jumps when replanning.
    wave=np.sin(np.linspace(0,np.pi,25))**2
    peak=rng.uniform(-1,1,14)*np.array([.008,.008,.008,.012,.012,.012,.025]*2)
    offset=(wave[:,None]*peak).astype(np.float32)
    out=base.copy()
    out[:25]+=offset
    return out,peak.tolist()

