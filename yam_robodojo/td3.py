"""CPU residual TD3. Replay stores executed normalized corrections, never privileged robot poses."""
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
import torch
from torch import nn
from residual_pilot import ResidualPilot


@dataclass(frozen=True)
class Config:
    capacity: int = 100000
    batch: int = 256
    warmup: int = 1000
    gamma: float = .997
    tau: float = .005
    delay: int = 2
    actor_lr: float = .0001
    critic_lr: float = .0003
    explore: float = .15
    smooth: float = .2
    noise_clip: float = .5
    seed: int = 42


class Replay:
    def __init__(self, capacity):
        self.rows = torch.empty(capacity, 129)
        self.count = 0

    def __len__(self):
        return min(self.count,len(self.rows))

    def add(self,x,u,r,y,terminated,truncated):
        row = torch.cat((x,u,torch.tensor([float(r)]),y,torch.tensor([float(terminated),float(truncated)])))
        if row.shape!=(129,) or not torch.isfinite(row).all() or (terminated and truncated) or u.abs().max()>1.001:
            raise ValueError("Invalid transition")
        self.rows[self.count%len(self.rows)].copy_(row.detach())
        self.count += 1

    def sample(self,n):
        return self.rows[torch.randint(len(self),(n,))].split([56,14,1,56,1,1],dim=1)


class TD3:
    def __init__(self,low,high,cfg=Config()):
        self.cfg = cfg
        if not (0 < cfg.batch <= cfg.capacity and 0 <= cfg.warmup and cfg.delay>0
                and 0 < cfg.gamma <= 1 and 0 < cfg.tau <= 1):
            raise ValueError("Invalid TD3 configuration")
        self.lo,self.hi = (torch.tensor(v,dtype=torch.float32) for v in (low,high))
        if self.lo.shape!=(14,) or self.hi.shape!=(14,) or not (self.lo<self.hi).all():
            raise ValueError("Invalid action bounds")
        torch.manual_seed(cfg.seed)
        self.net = ResidualPilot()
        self.target = deepcopy(self.net).requires_grad_(False)
        self.critics = nn.ModuleList([self.net.q1,self.net.q2])
        self.actor_opt = torch.optim.Adam(self.net.actor.parameters(),lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(),lr=cfg.critic_lr)
        self.replay = Replay(cfg.capacity)
        self.updates = 0
        self.episodes = 0

    def base(self,x):
        return x[...,28:42].clamp(self.lo,self.hi)

    def effective(self,x,a):
        return (a-self.base(x))/self.net.scale

    def command(self,x,network,noise=0.,limit=1.,warm=False):
        u = torch.zeros_like(self.base(x)) if warm else network.actor(x).tanh()
        if noise:
            u = u+(noise*torch.randn_like(u)).clamp(-limit,limit)
        return (self.base(x)+network.scale*u.clamp(-1,1)).clamp(self.lo,self.hi)

    @torch.no_grad()
    def act(self,x,mode):
        if mode=='base':
            return self.base(x)
        if mode not in ('train','eval'):
            raise ValueError(mode)
        training = mode=='train'
        return self.command(x,self.net,self.cfg.explore if training else 0.,
                            warm=training and self.replay.count<self.cfg.warmup)

    @torch.no_grad()
    def backup(self,r,y,terminated):
        c = self.cfg
        a = self.command(y,self.target,c.smooth,c.noise_clip)
        q1,q2 = self.target.values(y,self.effective(y,a))
        return r+c.gamma*(1-terminated)*torch.minimum(q1,q2)

    def update(self):
        c = self.cfg
        if len(self.replay)<c.batch or self.replay.count<c.warmup:
            return {}
        x,u,r,y,done,_ = self.replay.sample(c.batch)
        target = self.backup(r,y,done)
        q1,q2 = self.net.values(x,u)
        loss = (q1-target).square().mean()+(q2-target).square().mean()
        self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.critics.parameters(),10.,error_if_nonfinite=True)
        self.critic_opt.step()
        self.updates += 1
        metrics = dict(critic_loss=loss.item(),q_gap=(q1-q2).detach().abs().mean().item())
        if self.updates%c.delay==0:
            self.critics.requires_grad_(False)
            try:
                residual = self.effective(x,self.command(x,self.net))
                objective = -self.net.q1(torch.cat((x,residual),-1)).mean()
                self.actor_opt.zero_grad(set_to_none=True)
                objective.backward()
                nn.utils.clip_grad_norm_(self.net.actor.parameters(),10.,error_if_nonfinite=True)
                self.actor_opt.step()
                metrics['actor_loss'] = objective.item()
            finally:
                self.critics.requires_grad_(True)
            with torch.no_grad():
                for dst,src in zip(self.target.parameters(),self.net.parameters()):
                    dst.lerp_(src,c.tau)
        return metrics

    def save(self,path,protocol):
        path = Path(path)
        tmp = path.with_suffix('.partial')
        torch.save(dict(version=1,protocol=protocol,cfg=asdict(self.cfg),lo=self.lo,hi=self.hi,
                        net=self.net.state_dict(),target=self.target.state_dict(),
                        actor=self.actor_opt.state_dict(),critic=self.critic_opt.state_dict(),
                        updates=self.updates,episodes=self.episodes,count=self.replay.count,
                        rows=self.replay.rows[:len(self.replay)].clone(),rng=torch.get_rng_state()),tmp)
        tmp.replace(path)

    def load(self,path,protocol):
        s = torch.load(path,map_location='cpu',weights_only=True)
        if (s['version']!=1 or s['protocol']!=protocol or s['cfg']!=asdict(self.cfg)
                or not torch.equal(s['lo'],self.lo) or not torch.equal(s['hi'],self.hi)):
            raise ValueError("Incompatible checkpoint or protocol")
        for name,obj in [('net',self.net),('target',self.target),('actor',self.actor_opt),('critic',self.critic_opt)]:
            obj.load_state_dict(s[name])
        self.updates,self.episodes,self.replay.count = s['updates'],s['episodes'],s['count']
        self.replay.rows[:len(self.replay)].copy_(s['rows'])
        torch.set_rng_state(s['rng'])

