"""Neural network t -> [x, y], trained with data only or with data + physics (PINN).

All networks of an experiment are trained at once in a batch, but they are independent:
each one has its own seed, data, physics weight and drag.
"""
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from simulate_projectile import C, G, M, T_MAX

torch.set_default_dtype(torch.float64)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE = Path("trained")   # networks already trained
L_REF = 30.0      # length scale used to normalize the output (m)


class MLPBatch(torch.nn.Module):
    """B tanh multilayer perceptrons evaluated in parallel."""

    def __init__(self, seeds, width=32, depth=3):
        super().__init__()
        sizes = [1] + [width] * depth + [2]
        W = [[] for _ in sizes[1:]]
        for s in seeds:                       # separate Xavier initialization per seed
            g = torch.Generator().manual_seed(int(s))
            for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
                W[i].append(torch.randn(a, b, generator=g) * (2 / (a + b)) ** 0.5)
        self.W = torch.nn.ParameterList([torch.nn.Parameter(torch.stack(w)) for w in W])
        self.b = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.zeros(len(seeds), 1, n)) for n in sizes[1:]])

    def forward(self, t):                     # t: (B, N, 1) in seconds
        h = 2 * t / T_MAX - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = torch.baddbmm(b, h, W)
            if i < len(self.W) - 1:
                h = torch.tanh(h)
        return L_REF * h


def derivatives(net, t):
    """Position, velocity and acceleration of the network by automatic differentiation."""
    t = t.detach().requires_grad_(True)
    pos = net(t)

    def d_dt(f):
        return torch.cat([torch.autograd.grad(f[..., j].sum(), t, create_graph=True)[0]
                          for j in (0, 1)], -1)
    vel = d_dt(pos)
    return pos, vel, d_dt(vel)


def ode_residual(vel, acc, c, linear):
    """How much the equations of motion are violated (m/s^2)."""
    speed = (vel.pow(2).sum(-1, keepdim=True) + 1e-12).sqrt()
    k = c / M * torch.where(linear, torch.ones_like(speed), speed)
    return acc + k * vel + torch.tensor([0.0, G], device=vel.device)


def config(t, p, seed, lam=0.1, learn_c=False, linear=False, c_init=None):
    """One network to train. lam = 0: data only. lam > 0: PINN. learn_c: unknown drag."""
    if c_init is None:
        c_init = (0.1 if linear else 0.005) if learn_c else C
    return dict(t=t, p=p, seed=seed, lam=lam, learn_c=learn_c, linear=linear, c=c_init)


class NeuralProjectile:
    """Trains a batch of configurations with the same budget (Adam, steps and architecture)."""

    def __init__(self, configs, steps=6000, lr=5e-3, n_col=100):
        self.steps, self.lr, self.n_col = steps, lr, n_col
        # Fingerprint of data and options: if anything changes, the stored result is no longer valid
        h = hashlib.sha256(repr((steps, lr, n_col, L_REF, T_MAX, G, M)).encode())
        for q in configs:
            h.update(repr([float(q[k]) for k in ("seed", "lam", "learn_c", "linear", "c")]).encode())
            h.update(np.round(q["t"], 9).tobytes() + np.round(q["p"], 9).tobytes())
        self.key = h.hexdigest()
        col = lambda k: torch.tensor([float(q[k]) for q in configs], device=DEVICE)
        self.lam = col("lam")
        self.linear = col("linear").bool()[:, None, None]
        self.learn_c = col("learn_c")[:, None, None]
        self.log_c = col("c").log()[:, None, None].requires_grad_(True)
        self.net = MLPBatch([q["seed"] for q in configs]).to(DEVICE)
        # Padded data: w = 0 where there is no observation
        n = max(len(q["t"]) for q in configs)
        self.t, self.p = torch.zeros(len(configs), n, 1), torch.zeros(len(configs), n, 2)
        self.w = torch.zeros(len(configs), n, 1)
        for i, q in enumerate(configs):
            m = len(q["t"])
            self.t[i, :m, 0], self.p[i, :m] = torch.as_tensor(q["t"]), torch.as_tensor(q["p"])
            self.w[i, :m] = 1 / (2 * m)
        self.t, self.p, self.w = (a.to(DEVICE) for a in (self.t, self.p, self.w))

    @property
    def c(self):
        return self.log_c.detach().exp().cpu().numpy().ravel()

    def _grid(self, t):
        t = torch.as_tensor(np.asarray(t, float), device=DEVICE)
        return t.reshape(1, -1, 1).repeat(len(self.lam), 1, 1)

    def fit(self, name=None):
        """Train. With name, store the result in trained/ and reuse it if nothing has changed."""
        path = CACHE / f"{name}.pt"
        if name and path.exists():
            d = torch.load(path, map_location=DEVICE, weights_only=True)
            if d["key"] == self.key:
                self.net.load_state_dict(d["net"])
                self.log_c.data.copy_(d["log_c"])
                self.history = [(s, *(x.cpu().numpy() for x in xs)) for s, *xs in d["history"]]
                self.seconds = d["seconds"]
                return self
        t0 = time.time()
        self._train()
        self.seconds = time.time() - t0
        if name:
            CACHE.mkdir(exist_ok=True)
            torch.save({"key": self.key, "net": self.net.state_dict(), "log_c": self.log_c.detach(),
                        "history": [(s, *map(torch.as_tensor, xs)) for s, *xs in self.history],
                        "seconds": self.seconds}, path)
        return self

    def _train(self):
        t_col = self._grid(np.linspace(0, T_MAX, self.n_col))
        opt = torch.optim.Adam([{"params": list(self.net.parameters()), "lr": self.lr},
                                {"params": [self.log_c], "lr": 4 * self.lr}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.steps, eta_min=1e-5)
        self.history = []
        for step in range(self.steps):
            opt.zero_grad()
            data = (((self.net(self.t) - self.p) / L_REF).pow(2) * self.w).sum((1, 2))
            _, v, a = derivatives(self.net, t_col)
            res = ode_residual(v, a, self.log_c.exp(), self.linear) / G
            phys = res.pow(2).mean((1, 2))
            (data + self.lam * phys).sum().backward()
            self.log_c.grad *= self.learn_c          # known drag: not updated
            opt.step()
            sched.step()
            if step % 100 == 0 or step == self.steps - 1:
                self.history.append((step, data.detach().cpu().numpy(),
                                     phys.detach().cpu().numpy(), self.c))

    def predict(self, t):
        """List (one per network) of (position, velocity, acceleration), each (len(t), 2)."""
        out = [q.detach().cpu().numpy() for q in derivatives(self.net, self._grid(t))]
        return list(zip(*out))
