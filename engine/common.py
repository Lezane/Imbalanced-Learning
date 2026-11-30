import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def budget(default, description, language=False):
    parser = argparse.ArgumentParser(description=description)
    if language:
        group = parser.add_mutually_exclusive_group()
        group.add_argument('--epochs', type=int, help='Complete corpus passes; overrides default update budget')
        group.add_argument('--steps', type=int, help=f'Optimizer updates (default: {default})')
    else:
        parser.add_argument('--epochs', type=int, default=default)
    args = parser.parse_args()
    for value in vars(args).values():
        if value is not None and value < 1:
            parser.error('Training duration must be positive')
    if language and args.epochs is None and args.steps is None:
        args.steps = default
    return args

def output(name, settings):
    root = ROOT / 'outputs' / (name + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    root.mkdir(parents=True)
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in ROOT.rglob('*.py') if 'outputs' not in p.parts}
    (root/'manifest.json').write_text(json.dumps(dict(settings=settings, source_sha256=hashes,
        python=platform.python_version(), created_utc=datetime.now(timezone.utc).isoformat()), indent=2, default=str))
    print(f'Results: {root}', flush=True)
    return root

def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def summarize_curves(root, rows, metrics, x='epoch'):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df = pd.DataFrame(rows)
    keys = ['optimizer', 'lr', x]
    summary = df.groupby(keys)[metrics].agg(['mean', 'std', 'count'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(root/'seed_summary.csv', index=False)
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(9, 5))
        for (opt, lr), sub in summary.reset_index().groupby(['optimizer', 'lr']):
            y = sub[metric+'_mean'].to_numpy(dtype=float)
            sd = sub[metric+'_std'].fillna(0).to_numpy(dtype=float)
            xx = sub[x].to_numpy()
            ax.plot(xx, y, label=f'{opt} lr={lr:g}')
            ax.fill_between(xx, y-sd, y+sd, alpha=.12)
        ax.set(xlabel=x, ylabel=metric, title='Mean ± sample SD across seeds')
        ax.legend(fontsize=7); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(root/(metric+'.png'), dpi=150); plt.close(fig)
