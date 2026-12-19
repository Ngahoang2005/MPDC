"""MPDC: multi-path drift compensation of the Gaussian class memories, followed by classifier alignment (CA).

An old class c introduced at task s is stored as N(mu_s, Sigma_s) under the snapshot theta_s. At task t its
statistics under theta_t are estimated along every path "edge s -> k, then the chain of step maps k -> t", for
k = s+1..t (k = s+1 is the pure chain, k = t the direct edge from theta_s). Each map is a ridge regression towards
the identity with an unpenalised intercept, y = x + x B + b, fitted on the current task's images seen by both
snapshots; a Gaussian is moved by mu -> mu (I + B) + b, Sigma -> (I + B)^T Sigma (I + B) + eps I. The memory of c
for CA is the uniform mixture of the t - s path Gaussians. No old-class image is used.

Each path is updated incrementally: the paths of task t-1 are pushed through the step map t-1 -> t and the new
path k = t is the edge s -> t, so task t fits t maps (one per source snapshot) and keeps only the LoRA snapshots.
Everything runs after the SLDC step of a task inside rng_isolated(), so training is unchanged.
"""
import copy
import json
import logging
import math
import os
import random
from contextlib import contextmanager

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.sldc_modules import cholesky_manual_parallel, symmetric_cross_entropy_loss

CA_EPOCHS, CA_SAMPLES, CA_LR = 6, 1024, 5e-4  # as SLDC_Drift_Compensator.train_classifier_with_cached_samples
COV_EPS = 1e-2
EXTRA_CA_SEEDS = (71, 72, 73, 74)


@contextmanager
def rng_isolated():
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    np_state, py_state = np.random.get_state(), random.getstate()
    try:
        yield
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        np.random.set_state(np_state)
        random.setstate(py_state)


class Mom:
    """A Gaussian kept as (mean, cov) on the CPU; the Cholesky factor is built when CA samples it."""

    def __init__(self, mean, cov):
        self.mean, self.cov = mean.cpu(), cov.cpu()


class Mix:
    """Uniform mixture of Gaussians."""

    def __init__(self, parts):
        self.parts = parts
        self.w = torch.full((len(parts),), 1 / len(parts))

    def split(self, n):
        """Numbers of draws per part (sum n), by largest remainder."""
        x = self.w * n
        k = x.floor().long()
        k[torch.argsort(x - k, descending=True, stable=True)[:n - int(k.sum())]] += 1
        return k.tolist()


def _chol(g, dev):
    if getattr(g, 'L', None) is not None:  # GaussianStatistics of SLDC (new classes)
        return g.L.to(dev)
    cov = g.cov.to(dev)
    return cholesky_manual_parallel(cov + 1e-3 * torch.eye(cov.size(0), device=dev))


def _slice_cached(cached_Z, class_id, n):
    start = (class_id * n) % cached_Z.size(0)
    end = start + n
    if end <= cached_Z.size(0):
        return cached_Z[start:end]
    return torch.cat([cached_Z[start:], cached_Z[:end - cached_Z.size(0)]], dim=0)


def train_classifier(fc, inputs, targets, n_classes, gen):
    """The CA loop of SLDC, with the shuffles drawn from gen."""
    batch_size = 32 * n_classes // 10
    optimizer = torch.optim.Adam(fc.parameters(), lr=CA_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=CA_EPOCHS, eta_min=CA_LR / 10)
    fc.train()
    for _ in range(CA_EPOCHS):
        perm = torch.randperm(inputs.size(0), device=inputs.device, generator=gen)
        inputs, targets = inputs[perm], targets[perm]
        for start in range(0, inputs.size(0), batch_size):
            optimizer.zero_grad()
            loss = symmetric_cross_entropy_loss(fc(inputs[start:start + batch_size]), targets[start:start + batch_size])
            loss.backward()
            optimizer.step()
        scheduler.step()
    return fc


class MPDC:
    def __init__(self, args, compensator, convnet):
        self.comp = compensator
        self.device = compensator.device
        self.seed = args['seed']
        self.gamma = args['mpdc_gamma']
        self.extra_ca = args.get('mpdc_extra_ca', False)
        self.out_dir = args.get('out_dir')
        self.snaps = {}     # task -> LoRA parameters after the task
        self.snapnet = None
        self.intro = {}     # class -> task that introduced it
        self.paths = {}     # class -> {k: Mom}
        self.fcs = {}
        self.acc = []       # accuracy of MPDC after each task

    # ---- features of this task's augmented batches under every stored snapshot ----
    def start_task(self, learner):
        self.keys = list(range(learner._cur_task - 1))  # theta_{t-1} is the network before training
        if self.snapnet is None:
            self.snapnet = copy.deepcopy(learner._network.convnet).to(self.device).eval()
        self._buf = {k: [] for k in ['fb', 'fa', 'y', 'idx'] + self.keys}
        self.comp.batch_hook = self._collect

    @torch.no_grad()
    def _collect(self, model_before, model_after, inputs, targets, indices):
        self._buf['fb'].append(model_before.forward_features(inputs).cpu())
        self._buf['fa'].append(model_after.forward_features(inputs).cpu())
        for k in self.keys:
            self.snapnet.load_state_dict(self.snaps[k], strict=False)
            self._buf[k].append(self.snapnet.forward_features(inputs).cpu())
        self._buf['y'].append(targets.clone())
        self._buf['idx'].append(indices.clone())

    def process_task(self, learner, data_manager):
        self.comp.batch_hook = None
        conv = learner._network.convnet
        was_training = conv.training
        conv.eval()
        with rng_isolated():
            self._process(learner, data_manager)
        conv.train(was_training)
        self.snaps[learner._cur_task] = {n: p.detach().clone() for n, p in conv.named_parameters() if 'lora' in n}

    # ---- ridge map towards the identity ----
    def fit(self, Xr, Yr):
        """min ||(Y - X) - X B - 1 b^T||^2 + gamma ||B||^2 on u = f / sqrt(d); centering makes the intercept exact."""
        dev, g = self.device, self.gamma
        d = Xr.size(1)
        X, R = Xr.to(dev) / math.sqrt(d), (Yr.to(dev) - Xr.to(dev)) / math.sqrt(d)
        mx, mr = X.mean(0), R.mean(0)
        U, S, Vh = torch.linalg.svd(X - mx, full_matrices=False)
        keep = S > S[0] * 1e-6
        U, S, Vh = U[:, keep], S[keep], Vh[keep]
        B = Vh.T @ ((S / (S.pow(2) + g))[:, None] * (U.T @ (R - mr)))
        return {'B': B, 'b': (mr - mx @ B) * math.sqrt(d)}

    @staticmethod
    def apply(op, g):
        dev = op['B'].device
        A = torch.eye(op['B'].size(0), device=dev) + op['B']
        x = g.mean.to(dev)
        mean = x + x @ op['B'] + op['b']
        return Mom(mean, A.T @ g.cov.to(dev) @ A + COV_EPS * torch.eye(A.size(0), device=dev))

    def _process(self, learner, data_manager):
        t, known, total = learner._cur_task, learner._known_classes, learner._total_classes
        b, self._buf = self._buf, None
        self.fcs = {}
        orig = self.comp.original_stats
        new = {c: orig[c] for c in range(known, total)}
        for c in new:
            self.intro[c] = t
        self.last = t == data_manager.nb_tasks - 1
        if t == 0:
            return

        idx = torch.cat(b['idx'])
        Fo, Fn = torch.cat(b['fb'])[idx], torch.cat(b['fa'])[idx]  # the order of extract_features_before_after
        Xs = {k: torch.cat(b[k])[idx] for k in self.keys}
        Xs[t - 1] = Fo
        ops = {s: self.fit(Xs[s], Fn) for s in range(t)}  # edge s -> t; s = t-1 is the step map
        for c in range(known):
            s = self.intro[c]
            P = {k: self.apply(ops[t - 1], g) for k, g in self.paths.get(c, {}).items()} if s < t - 1 else {}
            P[t] = self.apply(ops[s], orig[c])
            self.paths[c] = P

        stats = {**{c: Mix(list(self.paths[c].values())) for c in range(known)}, **new}
        seeds = [('', self.seed * 1000 + t * 10 + 3)]
        if self.last and self.extra_ca:
            seeds += [(f'@{k}', self.seed * 100000 + t * 100 + k) for k in EXTRA_CA_SEEDS]
        for tag, sd in seeds:
            self.fcs['mpdc' + tag] = self._ca(learner._network.fc, stats, sd)

    # ---- CA on samples of the memories ----
    @torch.no_grad()
    def _samples(self, stats, gen):
        dev = self.device
        cached_Z = self.comp.cached_Z.to(dev)
        cached_Z = cached_Z[torch.randperm(cached_Z.size(0), device=dev, generator=gen)]
        samples, targets = [], []
        for c, g in stats.items():
            Z = _slice_cached(cached_Z, c, CA_SAMPLES)
            if isinstance(g, Mix):  # the class's draws split over the paths
                ch = torch.split(Z, g.split(Z.size(0)))
                samples.append(torch.cat([p.mean.to(dev) + z @ _chol(p, dev).t() for p, z in zip(g.parts, ch)]))
            else:
                samples.append(g.mean.to(dev) + Z @ _chol(g, dev).t())
            targets.append(torch.full((CA_SAMPLES,), c, device=dev))
        return torch.cat(samples), torch.cat(targets)

    def _ca(self, fc_init, stats, seed):
        gen = torch.Generator(device=self.device).manual_seed(seed)
        inputs, targets = self._samples(stats, gen)
        fc = copy.deepcopy(fc_init).to(self.device)
        return train_classifier(fc, inputs, targets, len(stats), gen)

    # ---- evaluation ----
    @torch.no_grad()
    def evaluate(self, learner):
        t = learner._cur_task
        fcs = {'sldc_none': learner.original_fc, 'sldc_beta1': learner.linear_fc,
               'sldc_beta2': learner.weak_nonlinear_fc}
        fcs = {k: v for k, v in fcs.items() if v is not None}
        fcs.update(self.fcs or {'mpdc': learner.original_fc})  # task 0: nothing to compensate
        loader = DataLoader(learner.test_loader.dataset, batch_size=learner.test_loader.batch_size, shuffle=False,
                            num_workers=3)
        hits, n = {k: 0 for k in fcs}, 0
        with rng_isolated():
            learner._network.eval()
            for _, x, y in loader:
                feats = learner._network.convnet(x.to(self.device))['features']
                n += y.numel()
                for k, fc in fcs.items():
                    hits[k] += int((fc(feats).argmax(dim=1).cpu() == y).sum())
        acc = {k: 100.0 * h / n for k, h in hits.items()}
        self.acc.append(acc['mpdc'])
        logging.info(f'[MPDC] task {t} acc: ' + json.dumps({k: round(v, 2) for k, v in acc.items()}))
        if self.last:
            last = np.mean([v for k, v in acc.items() if k.startswith('mpdc')])
            logging.info(f'[MPDC] Last = {last:.2f}  Avg = {np.mean(self.acc):.2f}')
        if self.out_dir:
            path = os.path.join(self.out_dir, f'seed{self.seed}')
            os.makedirs(path, exist_ok=True)
            with open(os.path.join(path, f'task{t}.json'), 'w') as f:
                json.dump({'task': t, 'acc': acc}, f)
