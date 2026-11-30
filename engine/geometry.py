"""Raw-gradient diagnostics adapted from additional-cifar10-experience.py.

See README.md and INCONSISTENCIES.md for the fixed unified protocol.
Support/rank snapshots and prefix means are empirical diagnostics, not a
measurement of the unknown theoretical pre-entry M_theta.
"""

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SOURCE_COMMIT = 'b27cd8e6e6b9e6366547e2f0eb00f09c3b1037b7'


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class CSVLog:
    """Stream records to disk; fixed schema, including blank unavailable values."""
    def __init__(self, path):
        self.file = path.open('w', newline='')
        self.writer = None

    def write(self, row):
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()


def dump_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def divide(x, y):
    return x / y if y else 0.0


def vector_stats(gradients, atol, rtol, eps):
    """Global support, including zero tensors for unused trainable parameters."""
    max_abs = max((float(g.detach().abs().max()) for g in gradients), default=0.0)
    threshold = atol + rtol * max_abs
    count = nonzero = selected = 0
    l1 = l2sq = sign_eps_sq = 0.0
    for raw in gradients:
        g = raw.detach().to(dtype=torch.float64)
        if not bool(torch.isfinite(g).all()):
            raise FloatingPointError('Non-finite raw gradient')
        a = g.abs()
        count += g.numel()
        nonzero += int(torch.count_nonzero(g))
        selected += int((a > threshold).sum())
        l1 += float(a.sum())
        l2sq += float(g.square().sum())
        sign_eps_sq += float((a / (a + eps)).square().sum())
    return dict(
        parameter_count=count, support_nonzero=nonzero,
        support_fraction=divide(nonzero, count), support_threshold=threshold,
        support_thresholded=selected, support_thresholded_fraction=divide(selected, count),
        sqrt_support_nonzero=math.sqrt(nonzero),
        sqrt_support_thresholded=math.sqrt(selected),
        support_participation=divide(l1*l1, l2sq), grad_l1=l1,
        grad_l2=math.sqrt(l2sq), grad_linf=max_abs,
        sign_alignment_scale=divide(l1, math.sqrt(nonzero)),
        adam_eps_sign_direction_l2=math.sqrt(sign_eps_sq),
    )


def matrix_stats(raw, args):
    """Threshold the singular values of the raw gradient, never G.T@G."""
    original_eps = torch.finfo(raw.dtype).eps
    target = args.svd_device
    if target == 'auto':
        target = str(raw.device) if raw.device.type in ('cpu', 'cuda') else 'cpu'
    g = raw.detach().reshape(raw.shape[0], -1).to(device=target, dtype=torch.float64)
    if not bool(torch.isfinite(g).all()):
        raise FloatingPointError('Non-finite matrix gradient')
    s = torch.linalg.svdvals(g)
    spectral = float(s[0]) if s.numel() else 0.0
    rtol = args.rank_rtol if args.rank_rtol is not None else max(g.shape)*original_eps
    tol = args.rank_atol + rtol*spectral
    fro2 = float(s.square().sum())
    nuc = float(s.sum())
    retained = s[s > tol]
    return dict(
        rows=g.shape[0], cols=g.shape[1], max_rank=min(g.shape),
        numerical_rank=int(retained.numel()), rank_tol=tol, rank_rtol=rtol,
        rank_tol_times_0_1=int((s > 0.1*tol).sum()),
        rank_tol_times_10=int((s > 10*tol).sum()),
        stable_rank=divide(fro2, spectral*spectral),
        nuclear_participation_rank=divide(nuc*nuc, fro2),
        grad_nuclear=nuc, grad_spectral=spectral, grad_frobenius=math.sqrt(fro2),
        retained_nuclear=float(retained.sum()),
    )


def geometry(model, matrix_ids, args):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    gradients = [p.grad if p.grad is not None else torch.zeros_like(p) for _, p in named]
    result = vector_stats(gradients, args.support_atol, args.support_rtol, args.adam_eps)
    result['unused_parameter_tensors'] = sum(p.grad is None for _, p in named)
    layers = []
    for (name, p), g in zip(named, gradients):
        if id(p) in matrix_ids:
            layers.append({'layer': name, **matrix_stats(g, args)})
    if layers:
        rank = sum(v['numerical_rank'] for v in layers)
        capacity = sum(v['max_rank'] for v in layers)
        fro2 = sum(v['grad_frobenius']**2 for v in layers)
        nuc = sum(v['grad_nuclear'] for v in layers)
        spectral = max(v['grad_spectral'] for v in layers)
        result.update(
            matrix_block_count=len(layers), matrix_rank_sum=rank,
            matrix_max_rank_sum=capacity, matrix_rank_fraction=divide(rank, capacity),
            sqrt_matrix_rank_sum=math.sqrt(rank),
            matrix_rank_sum_tol_times_0_1=sum(v['rank_tol_times_0_1'] for v in layers),
            matrix_rank_sum_tol_times_10=sum(v['rank_tol_times_10'] for v in layers),
            matrix_stable_rank_sum=sum(v['stable_rank'] for v in layers),
            matrix_nuclear_participation_rank_sum=sum(v['nuclear_participation_rank'] for v in layers),
            block_diagonal_stable_rank=divide(fro2, spectral*spectral),
            block_diagonal_nuclear_participation_rank=divide(nuc*nuc, fro2),
            matrix_nuclear_sum=nuc, matrix_frobenius=math.sqrt(fro2),
            truncated_block_polar_alignment_scale=divide(
                sum(v['retained_nuclear'] for v in layers), math.sqrt(rank)),
        )
    return result, layers


def group_counts(logits, labels, minority):
    correct = logits.detach().argmax(dim=1).eq(labels)
    return [int((correct & minority).sum()), int(minority.sum()),
            int((correct & ~minority).sum()), int((~minority).sum())]


def accuracy_fields(counts):
    c0, n0, c1, n1 = counts
    return dict(s0_accuracy=100*c0/n0 if n0 else None,
                s1_accuracy=100*c1/n1 if n1 else None, s0_count=n0, s1_count=n1)


def forward_batch(model, batch, device):
    """Preserve separate numeric/categorical tensors for tabular models."""
    batch = [tensor.to(device) for tensor in batch]
    if len(batch) == 3:
        x, y, minority = batch
        return model(x), y, minority.bool()
    if len(batch) == 4:
        x_num, x_cat, y, minority = batch
        return model(x_num, x_cat), y, minority.bool()
    raise ValueError('Expected image (3 fields) or tabular (4 fields) batch')


def evaluate(model, loader, device, gradient=False):
    """Exact sample-weighted full empirical gradient, holding BN buffers fixed."""
    was_training = model.training
    model.eval()
    if gradient:
        model.zero_grad(set_to_none=True)
    total_loss = 0.0
    counts = [0, 0, 0, 0]
    n = len(loader.dataset)
    seen = 0
    try:
        with torch.set_grad_enabled(gradient):
            for batch in loader:
                logits, y, minority = forward_batch(model, batch, device)
                loss_sum = nn.functional.cross_entropy(logits, y, reduction='sum')
                if not bool(torch.isfinite(loss_sum)):
                    raise FloatingPointError('Non-finite full-dataset loss')
                if gradient:
                    (loss_sum / n).backward()
                total_loss += float(loss_sum.detach())
                counts = [a+b for a, b in zip(counts, group_counts(logits, y, minority))]
                seen += y.numel()
    finally:
        model.train(was_training)
    if seen != n or n == 0:
        raise ValueError('Evaluation must cover the full, nonempty dataset exactly once')
    return dict(loss=total_loss/n, **accuracy_fields(counts))


def make_optimizers(name, model, args):
    from .optimizers.muon import Muon
    params = [p for p in model.parameters() if p.requires_grad]
    # Match each task's existing Muon parameter partition exactly.
    if getattr(args, 'is_cifar', True):
        matrix_ids = {id(m.weight) for m in model.modules() if isinstance(m, nn.Conv2d)}
    else:
        matrix_ids = {id(m.weight) for n, m in model.named_modules()
                      if isinstance(m, nn.Linear) and m.weight is not None
                      and 'head' not in n and 'classifier' not in n}
    if name == 'AdamW':
        opts = [torch.optim.AdamW(params, lr=args.adam_lr, betas=(0., 0.),
                                 eps=args.adam_eps, weight_decay=args.adam_wd)]
    elif name == 'SGD':
        opts = [torch.optim.SGD(params, lr=args.sgd_lr, momentum=0., weight_decay=args.sgd_wd)]
    else:
        matrices = [p for p in params if id(p) in matrix_ids]
        auxiliary = [p for p in params if id(p) not in matrix_ids]
        opts = [Muon(matrices, lr=args.muon_lr, momentum=0., nesterov=True),
                torch.optim.AdamW(auxiliary, lr=args.muon_aux_lr, betas=(0., 0.),
                                  eps=args.adam_eps, weight_decay=args.muon_aux_wd)]
    assigned = [id(p) for opt in opts for group in opt.param_groups for p in group['params']]
    if len(assigned) != len(set(assigned)) or set(assigned) != {id(p) for p in params}:
        raise RuntimeError('Every trainable parameter must belong to exactly one optimizer')
    # Compare support on every trajectory; expensive matrix ranks only on Muon.
    return opts, matrix_ids if name == 'Muon' else set()


def tensor_digest(tensors):
    digest = hashlib.sha256()
    for t in tensors:
        a = t.detach().cpu().contiguous().numpy()
        digest.update(str((a.shape, a.dtype)).encode())
        digest.update(memoryview(a).cast('B'))
    return digest.hexdigest()


def fit(model, train_dataset, test_dataset, name, args, run_dir):
    device = next(model.parameters()).device
    seed_all(args.run_seed)  # Paired dropout draws; evaluation consumes a separate RNG.
    train = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                       drop_last=True, generator=torch.Generator().manual_seed(args.run_seed))
    evaluation_rng = torch.Generator().manual_seed(args.run_seed + 1)
    train_eval = DataLoader(train_dataset, batch_size=args.eval_batch_size,
                            shuffle=False, generator=evaluation_rng)
    test_eval = DataLoader(test_dataset, batch_size=args.eval_batch_size,
                           shuffle=False, generator=evaluation_rng)
    if not len(train):
        raise ValueError('Batch size exceeds retained training set')
    opts, matrix_ids = make_optimizers(name, model, args)
    schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=args.epochs) for o in opts]
    dump_json(run_dir / 'optimizer_settings.json', [
        {'optimizer': type(o).__name__, 'groups': [
            {k: v for k, v in g.items() if k != 'params'} for g in o.param_groups]} for o in opts])
    logs = {key: CSVLog(run_dir / (key + '.csv')) for key in ['steps', 'epochs', 'matrix_layers']}
    history, prefix, step = [], {}, 0
    total_steps = args.epochs * len(train)

    def record_geometry(scope, epoch):
        values, layers = geometry(model, matrix_ids, args)
        for row in layers:
            logs['matrix_layers'].write(dict(scope=scope, epoch=epoch, step=step, **row))
        return values

    def record_epoch(epoch):
        tr = evaluate(model, train_eval, device, gradient=True)
        values = record_geometry('full_train_eval_mode', epoch)
        model.zero_grad(set_to_none=True)
        te = evaluate(model, test_eval, device)
        row = dict(epoch=epoch, step=step, **{'train_'+k: v for k, v in tr.items()},
                   **{'test_'+k: v for k, v in te.items()}, **values)
        logs['epochs'].write(row)
        history.append(row)
        print(f'{args.run_arch} {name} seed={args.run_seed} epoch={epoch}/{args.epochs} '
              f'train S0/S1={tr["s0_accuracy"]:.2f}/{tr["s1_accuracy"]:.2f}% '
              f'support={values["support_nonzero"]}', flush=True)

    try:
        record_epoch(0)
        for epoch in range(1, args.epochs+1):
            model.train()
            for batch_index, batch in enumerate(train, 1):
                step += 1
                model.zero_grad(set_to_none=True)
                logits, y, minority = forward_batch(model, batch, device)
                loss = nn.functional.cross_entropy(logits, y)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f'Non-finite loss at step {step}')
                loss.backward()
                lr = opts[0].param_groups[0]['lr']
                sampled = step == 1 or step % args.diagnostic_every == 0 or step == total_steps
                if sampled:
                    values = record_geometry('minibatch_train_mode_pre_update', epoch)
                    for key in ['sqrt_support_nonzero', 'sqrt_support_thresholded', 'sqrt_matrix_rank_sum']:
                        if key in values:
                            accum = prefix.setdefault(key, [0., 0., 0., 0])
                            accum[0] += values[key]
                            accum[1] += lr*values[key]
                            accum[2] += lr
                            accum[3] += 1
                            values[key+'_sampled_prefix_mean'] = accum[0]/accum[3]
                            values[key+'_sampled_lr_weighted_prefix_mean'] = divide(accum[1], accum[2])
                    last_keys = list(values)
                else:
                    values = {k: None for k in last_keys}
                # Accuracy and loss refer to this same minibatch BEFORE the update.
                logs['steps'].write(dict(epoch=epoch, batch=batch_index, step=step, lr=lr,
                    auxiliary_lr=opts[1].param_groups[0]['lr'] if len(opts) > 1 else None,
                    batch_loss=float(loss.detach()), **accuracy_fields(group_counts(logits, y, minority)),
                    geometry_sampled=sampled, **values))
                for opt in opts:
                    opt.step()
            record_epoch(epoch)
            for scheduler in schedulers:
                scheduler.step()
        torch.save({'model': model.state_dict(), 'optimizers': [o.state_dict() for o in opts],
                    'schedulers': [s.state_dict() for s in schedulers],
                    'epoch': args.epochs, 'step': step, 'args': vars(args)},
                   run_dir / 'final_checkpoint.pt')
    finally:
        for log in logs.values():
            log.close()
    return history


def summarize(root, histories, plots=True):
    """The independent unit is a seed, never a batch or a layer."""
    log = CSVLog(root / 'epoch_summary.csv')
    summaries = {}
    try:
        for (arch, name), runs in histories.items():
            rows = []
            for epoch in range(len(runs[0])):
                row = dict(arch=arch, optimizer=name, epoch=epoch, n_runs=len(runs))
                for key in runs[0][epoch]:
                    if key in ('epoch', 'step'):
                        continue
                    vals = [run[epoch][key] for run in runs if run[epoch][key] is not None]
                    row[key+'_mean'] = statistics.mean(vals) if vals else None
                    row[key+'_std'] = statistics.stdev(vals) if len(vals) > 1 else None
                rows.append(row)
            summaries[arch, name] = rows
        # Union schema: Muon has additional fields; they remain blank for others.
        fields = list(dict.fromkeys(k for rows in summaries.values() for row in rows for k in row))
        for rows in summaries.values():
            for row in rows:
                log.write({key: row.get(key) for key in fields})
    finally:
        log.close()
    if not plots:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for arch in dict.fromkeys(k[0] for k in summaries):
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
        panels = [('train_s0_accuracy', 'S0: minority, train accuracy (%)'),
                  ('train_s1_accuracy', 'S1: remaining examples, train accuracy (%)'),
                  ('sqrt_support_nonzero', 'Full-gradient sqrt(nonzero support)'),
                  ('sqrt_matrix_rank_sum', 'Muon: sqrt(sum of numerical block ranks)')]
        for ax, (metric, label) in zip(axes.flat, panels):
            drawn = False
            for (a, name), rows in summaries.items():
                if a != arch or metric+'_mean' not in rows[0]:
                    continue
                x = np.array([r['epoch'] for r in rows])
                y = np.array([r[metric+'_mean'] for r in rows])
                sd = np.array([r[metric+'_std'] or 0. for r in rows])
                ax.plot(x, y, label=name)
                ax.fill_between(x, y-sd, y+sd, alpha=.15)
                drawn = True
            ax.set(xlabel='Epoch', ylabel=label)
            ax.grid(alpha=.2)
            if drawn:
                ax.legend()
        fig.suptitle(f'{arch}: mean +/- sample SD across seeds; geometry in eval mode')
        fig.savefig(root / f'{arch}_epoch_curves.png', dpi=160)
        plt.close(fig)


def self_test():
    """Analytic diagnostics, zero cases, accumulation, BN isolation, no downloads."""
    from types import SimpleNamespace
    a = SimpleNamespace(svd_device='cpu', rank_atol=0., rank_rtol=1e-10)
    v = vector_stats([torch.tensor([0., -3., 4.])], 0., 0., 1e-8)
    assert v['support_nonzero'] == 2 and v['grad_l1'] == 7
    assert math.isclose(v['support_participation'], 49/25)
    m = matrix_stats(torch.diag(torch.tensor([3., 4., 0.])), a)
    assert m['numerical_rank'] == 2
    assert math.isclose(m['stable_rank'], 25/16)
    assert math.isclose(m['nuclear_participation_rank'], 49/25)
    z = matrix_stats(torch.zeros(2, 3), a)
    assert z['numerical_rank'] == z['stable_rank'] == z['nuclear_participation_rank'] == 0
    zv = vector_stats([torch.zeros(4)], 0., 0., 1e-8)
    assert zv['support_nonzero'] == zv['support_participation'] == 0
    assert matrix_stats(torch.ones(2, 3, 2, 2), a)['numerical_rank'] == 1
    threshold = vector_stats([torch.tensor([1., 1e-8]), torch.tensor([0.])], 0., 1e-6, 1e-8)
    assert threshold['support_nonzero'] == 2 and threshold['support_thresholded'] == 1
    # Sign cancellation: stats(mean g) is not mean(stats(g)).
    assert vector_stats([torch.tensor([1.])+torch.tensor([-1.])], 0., 0., 1e-8)['support_nonzero'] == 0
    seed_all(5)
    net = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.Linear(4, 2)).double()
    ds = TensorDataset(torch.randn(5, 3, dtype=torch.float64),
                       torch.tensor([0, 1, 0, 1, 0]), torch.tensor([True, False, False, False, True]))
    buffers = {k: v.clone() for k, v in net.named_buffers()}
    net.train()
    result = evaluate(net, DataLoader(ds, batch_size=2), 'cpu', gradient=True)
    assert net.training and result['s0_count'] == 2 and result['s1_count'] == 3
    assert all(torch.equal(v, buffers[k]) for k, v in net.named_buffers())
    accumulated = [p.grad.clone() for p in net.parameters()]
    net.eval()
    net.zero_grad()
    nn.functional.cross_entropy(net(ds.tensors[0]), ds.tensors[1]).backward()
    for actual, p in zip(accumulated, net.parameters()):
        torch.testing.assert_close(actual, p.grad, rtol=1e-10, atol=1e-12)
    assert accuracy_fields([0, 0, 1, 2])['s0_accuracy'] is None
    print('Self-tests passed: support/rank identities, zero/threshold cases, group counts, '
          'full-gradient sample weighting, and BatchNorm buffer preservation.')
