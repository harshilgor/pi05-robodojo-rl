"""One shared closed-loop residual actor and two independent Q functions for a TD3 pilot.

No privileged poses, task IDs or reward inputs. The base plan implicitly carries
the instruction. Optional cached visual features must come from the frozen policy.
"""
import torch
from torch import nn


class ResidualPilot(nn.Module):
    def __init__(self, feature_dim=0, width=128):
        super().__init__()
        # State, previous applied command, current frozen command, and a look-ahead target.
        n = 4 * 14 + feature_dim
        def network(size, out):
            return nn.Sequential(nn.Linear(size,width),nn.SiLU(),nn.Linear(width,width),
                                 nn.SiLU(),nn.Linear(width,out))
        self.actor = network(n,14)
        self.q1 = network(n+14,1)
        self.q2 = network(n+14,1)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.register_buffer("scale",torch.tensor(([.015]*6+[.04])*2))

    def propose(self, state, previous, base, future, low, high, features=None):
        parts = [state,previous,base,future]
        if features is not None:
            parts.append(features)
        x = torch.cat(parts,dim=-1)
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite input")
        bounded = torch.clamp(base,min=low,max=high)
        correction = self.scale * self.actor(x).tanh()
        applied = torch.clamp(bounded+correction,min=low,max=high)
        # Critics consume the effective correction, after saturation.
        return applied, x, (applied-bounded)/self.scale

    def values(self, x, effective):
        xu=torch.cat([x,effective],dim=-1)
        return self.q1(xu),self.q2(xu)


if __name__=="__main__":
    import time
    import json
    import numpy as np
    torch.manual_seed(42)
    torch.set_num_threads(1)
    net=ResidualPilot().eval()
    inputs=[torch.zeros(1,14) for _ in range(4)]+[-torch.ones(14),torch.ones(14)]
    with torch.inference_mode():
        for _ in range(100):
            net.propose(*inputs)
        times=[]
        for _ in range(1000):
            start=time.perf_counter_ns()
            net.propose(*inputs)
            times.append((time.perf_counter_ns()-start)/1e6)
    print(json.dumps(dict(actor_parameters=sum(p.numel() for p in net.actor.parameters()),
                          actor_and_critics=sum(p.numel() for p in net.parameters()),
                          cpu_median_ms=float(np.median(times)),cpu_p95_ms=float(np.percentile(times,95)))))

