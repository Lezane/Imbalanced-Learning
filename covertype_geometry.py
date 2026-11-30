"""FT-Transformer/Covertype gradient geometry with fixed paper hyperparameters.

Only --epochs is configurable. S0=Aspen. Three paired seeds: 40,41,42.
Raw gradient support is measured for all optimizers; numerical matrix ranks
are measured on Muon's internal Linear weights, excluding its auxiliary group.
Full-gradient snapshots and running minibatch averages are distinct diagnostics;
neither is the theoretical pre-entry M_theta, because entry time is unknown.
"""
import copy
from types import SimpleNamespace
from pathlib import Path
import torch
from engine.common import budget, output
from engine import config, geometry as g

SEEDS = (40, 41, 42)


def settings(epochs):
    return SimpleNamespace(epochs=epochs, batch_size=128, eval_batch_size=128,
        svd_device='auto', support_atol=0., support_rtol=1e-6,
        rank_atol=0., rank_rtol=None, adam_eps=1e-8,
        adam_lr=.001, adam_wd=.001, sgd_lr=.05, sgd_wd=.001,
        muon_lr=.005, muon_aux_lr=.001, muon_aux_wd=.001,
        diagnostic_every=1, run_arch='fttransformer', is_cifar=False)


def plot_running_factors(root):
    """Summarize epoch-end prefix means without loading all steps into memory."""
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    columns = ['sqrt_support_nonzero', 'sqrt_support_thresholded', 'sqrt_matrix_rank_sum']
    suffixes = ['_sampled_prefix_mean', '_sampled_lr_weighted_prefix_mean']
    rows = []
    for name in ('AdamW', 'SGD', 'Muon'):
        for seed in SEEDS:
            path = root/name/f'seed_{seed}'/'steps.csv'
            # One row per epoch, retaining only the last update of each epoch.
            last = {}
            for chunk in pd.read_csv(path, chunksize=10000):
                for epoch, group in chunk.groupby('epoch', sort=False):
                    last[int(epoch)] = group.iloc[-1]
            for epoch, row in sorted(last.items()):
                record = dict(optimizer=name, seed=seed, epoch=epoch)
                for metric in columns:
                    for suffix in suffixes:
                        key = metric+suffix
                        if key in row: record[key] = row[key]
                rows.append(record)
    df = pd.DataFrame(rows)
    df.to_csv(root/'prefix_factors_per_seed.csv', index=False)
    metrics = [c for c in df if c not in ('optimizer','seed','epoch')]
    summary = df.groupby(['optimizer','epoch'])[metrics].agg(['mean','std','count'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(root/'prefix_factor_summary.csv', index=False)
    fig, axes = plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for col, metric in enumerate(('sqrt_support_nonzero','sqrt_matrix_rank_sum')):
        for row, suffix in enumerate(suffixes):
            ax = axes[row,col]
            for name, frame in summary.groupby('optimizer'):
                if col == 1 and name != 'Muon': continue
                key = metric+suffix
                y=frame[key+'_mean'].to_numpy(dtype=float)
                sd=frame[key+'_std'].fillna(0).to_numpy(dtype=float)
                x=frame.epoch.to_numpy()
                ax.plot(x,y,label=name);ax.fill_between(x,y-sd,y+sd,alpha=.15)
            ax.set(xlabel='Epoch',ylabel=('Mean sqrt(support)' if col==0 else 'Mean sqrt(sum of block ranks)'),
                   title='Update-weighted prefix' if row==0 else 'Main-LR-weighted prefix')
            ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Covertype / FT-Transformer: empirical running factors, mean ± sample SD')
    fig.savefig(root/'fttransformer_running_factors.png',dpi=160)
    plt.close(fig)


def main():
    args = budget(50, __doc__)
    from engine.data.covertype import get_covertype_dataloaders
    from engine.models.tabular import FTTransformerWrapper
    a = settings(args.epochs)
    root = output('covertype_geometry',dict(**vars(a),seeds=SEEDS,
        minority='Aspen (Cover_Type=5)',schedule='cosine, T_max=epochs',
        torch_version=torch.__version__,device=str(config.DEVICE)))
    histories = {}
    g.dump_json(root/'status.json',dict(status='running'))
    try:
        for seed in SEEDS:
            g.seed_all(seed)
            train, _, test, n_features, cards = get_covertype_dataloaders(128, seed)
            # Identical model initialization across the three optimizers.
            g.seed_all(seed)
            base = FTTransformerWrapper(n_features,cards)
            config.initialize_weights(base,num_classes=2)
            a.run_seed = seed
            for name in ('AdamW','SGD','Muon'):
                run = root/name/f'seed_{seed}'
                run.mkdir(parents=True)
                model = copy.deepcopy(base).to(config.DEVICE)
                g.dump_json(run/'initial_state.json',dict(sha256=g.tensor_digest(model.state_dict().values())))
                history = g.fit(model,train.dataset,test.dataset,name,a,run)
                histories.setdefault(('fttransformer',name),[]).append(history)
                del model
        g.summarize(root,histories)
        plot_running_factors(root)
        import pandas as pd
        frame = pd.read_csv(root/'epoch_summary.csv')
        frame[(frame.epoch>0)&(frame.epoch%5==0)].to_csv(root/'geometry_every_5_epochs.csv',index=False)
    except Exception as exc:
        g.dump_json(root/'status.json',dict(status='failed',error=str(exc)))
        raise
    g.dump_json(root/'status.json',dict(status='completed'))


if __name__ == '__main__': main()
