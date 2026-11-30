import copy
import json
import math
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from . import config
from .common import budget, output, write_csv, summarize_curves
from .geometry import seed_all, tensor_digest, CSVLog
from .optimizers.muon import Muon

# Table 15 for Covertype. CIFAR sweep is an explicit extension (paper gives one LR).
GRIDS = {
 'covertype': {'AdamW': (1e-4,3e-4,1e-3,3e-3,1e-2), 'SGD': (.01,.02,.05,.1,.2), 'Muon': (.001,.002,.005,.01,.02)},
 'cifar10': {'AdamW': (1e-4,3e-4,1e-3,3e-3,1e-2), 'SGD': (.01,.02,.05,.1,.2), 'Muon': (.002,.005,.01,.02,.05)}
}

def make_optimizers(name, model, lr, cifar):
    if name == 'AdamW':
        opts = [torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.,0.), eps=1e-8, weight_decay=.001)]
    elif name == 'SGD':
        opts = [torch.optim.SGD(model.parameters(), lr=lr, momentum=0., weight_decay=.001)]
    else:
        matrix_ids = set()
        for n, m in model.named_modules():
            if (cifar and isinstance(m, torch.nn.Conv2d)) or (not cifar and isinstance(m, torch.nn.Linear) and 'head' not in n and 'classifier' not in n):
                matrix_ids.add(id(m.weight))
        matrices = [p for p in model.parameters() if id(p) in matrix_ids]
        aux = [p for p in model.parameters() if id(p) not in matrix_ids]
        opts = [Muon(matrices, lr=lr, momentum=0.),
                torch.optim.AdamW(aux, lr=.001, betas=(0.,0.), eps=1e-8, weight_decay=.01 if cifar else .001)]
    ids = [id(p) for o in opts for g in o.param_groups for p in g['params']]
    assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in model.parameters()}
    return opts

def unpack(model, batch, device, cifar):
    batch = [b.to(device) for b in batch]
    return (model(batch[0]), batch[1], batch[2]) if cifar else (model(batch[0], batch[1]), batch[2], batch[3])

@torch.no_grad()
def evaluate(model, loader, device, cifar):
    model.eval()
    counts = [0,0]; sums = [0.,0.]; correct = [0,0]
    for batch in loader:
        logits, y, minority = unpack(model, batch, device, cifar)
        loss = F.cross_entropy(logits, y, reduction='none')
        if not torch.isfinite(loss).all():
            raise FloatingPointError('Non-finite evaluation loss')
        for g, mask in enumerate((minority.bool(), ~minority.bool())):
            counts[g] += int(mask.sum())
            sums[g] += float(loss[mask].double().sum())
            correct[g] += int((logits.argmax(-1)[mask] == y[mask]).sum())
    n = sum(counts)
    if not n:
        raise ValueError('Empty evaluation dataset')
    result = {'loss':sum(sums)/n}
    for g in (0,1):
        result.update({f'L{g}':sums[g]/n, f'group{g}_mean_loss':sums[g]/counts[g] if counts[g] else None,
                       f'S{g}_accuracy':100*correct[g]/counts[g] if counts[g] else None, f'S{g}_count':counts[g]})
    return result

def tables(root, rows, dataset):
    import pandas as pd
    df = pd.DataFrame(rows)
    df = df[df.epoch > 0]
    windows, thresholds = [], []
    for (opt, lr, seed), run in df.groupby(['optimizer','lr','seed']):
        run = run.sort_values('epoch')
        for end in (30,50):
            if run.epoch.max() >= end:
                vals = run[run.epoch <= end].select_dtypes('number').mean()
                windows.append(dict(optimizer=opt, lr=lr, seed=seed, first_epoch=1,last_epoch=end,
                    **{k:vals[k] for k in vals.index if 'accuracy' in k or 'loss' in k or k.endswith(('L0','L1'))}))
        scope = 'train' if dataset == 'cifar10' else 'test'
        a = run[f'{scope}_S1_accuracy'].expanding().mean()
        b = run[f'{scope}_S0_accuracy'].expanding().mean()
        for target in ((70,80,90,95) if dataset == 'cifar10' else (80,85)):
            idx = (a-target).abs().idxmin()
            thresholds.append(dict(optimizer=opt,lr=lr,seed=seed,target=target,rule='closest cumulative epoch mean',
                epoch=int(run.loc[idx,'epoch']),S1=float(a.loc[idx]),S0=float(b.loc[idx]),
                first_crossing_epoch=next((int(run.loc[i,'epoch']) for i in a.index if a.loc[i]>=target),None)))
    write_csv(root/'window_means_per_seed.csv', windows)
    if windows:
        w=pd.DataFrame(windows)
        w.groupby(['optimizer','lr','first_epoch','last_epoch']).agg({c:['mean','std','count'] for c in w if 'accuracy' in c or 'loss' in c or c.endswith(('L0','L1'))}).to_csv(root/'window_means_across_seeds.csv')
    write_csv(root/'thresholds_per_seed.csv', thresholds)

def main(dataset):
    args = budget(200 if dataset=='cifar10' else 50, dataset+' fixed model and five-LR sweep')
    cifar = dataset=='cifar10'
    seeds = (40,41,42)
    device = config.DEVICE
    root = output(dataset, dict(epochs=args.epochs, seeds=seeds, grids=GRIDS[dataset], batch_size=128,
        schedule='cosine T_max=epochs', minority='original car' if cifar else 'Aspen Cover_Type=5',
        auxiliary_lr=.001, auxiliary_wd=.01 if cifar else .001, torch=torch.__version__))
    rows=[]; failures=[]
    for seed in seeds:
        seed_all(seed)
        if cifar:
            from .data.cifar import get_cifar10_dataloaders
            from .models.cifar import get_cifar10_model
            train, ev, test = get_cifar10_dataloaders(128,95.,seed)
            seed_all(seed); base=get_cifar10_model('resnet10','cpu')
        else:
            from .data.covertype import get_covertype_dataloaders
            from .models.tabular import FTTransformerWrapper
            train, ev, test, nf, cards=get_covertype_dataloaders(128,seed)
            seed_all(seed); base=FTTransformerWrapper(nf,cards)
        config.initialize_weights(base, num_classes=9 if cifar else 2)
        for name, rates in GRIDS[dataset].items():
            for lr in rates:
                run_dir=root/f'{name}_lr_{lr:g}_seed_{seed}'; run_dir.mkdir()
                seed_all(seed); model=copy.deepcopy(base).to(device)
                train=DataLoader(train.dataset,batch_size=128,shuffle=True,drop_last=True,
                    generator=torch.Generator().manual_seed(seed))
                ev=DataLoader(ev.dataset,batch_size=128,generator=torch.Generator().manual_seed(seed+1))
                test=DataLoader(test.dataset,batch_size=128,generator=torch.Generator().manual_seed(seed+2))
                opts=make_optimizers(name,model,lr,cifar)
                sched=[torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=args.epochs) for o in opts]
                (run_dir/'settings.json').write_text(json.dumps(dict(initial_state_sha256=tensor_digest(model.state_dict().values()),
                    optimizers=[{k:v for k,v in o.param_groups[0].items() if k!='params'} for o in opts]),indent=2))
                log=CSVLog(run_dir/'epochs.csv')
                try:
                    for epoch in range(args.epochs+1):
                        if epoch:
                            model.train()
                            for batch in train:
                                model.zero_grad(set_to_none=True)
                                logits,y,_=unpack(model,batch,device,cifar)
                                loss=F.cross_entropy(logits,y)
                                if not torch.isfinite(loss): raise FloatingPointError('Non-finite training loss')
                                loss.backward()
                                for o in opts:o.step()
                        row=dict(optimizer=name,lr=lr,seed=seed,epoch=epoch)
                        for scope,loader in [('train',ev),('test',test)]:
                            row.update({scope+'_'+k:v for k,v in evaluate(model,loader,device,cifar).items()})
                        log.write(row);rows.append(row)
                        print(f'{name} lr={lr:g} seed={seed} epoch={epoch}: S0={row["test_S0_accuracy"]:.2f} S1={row["test_S1_accuracy"]:.2f}',flush=True)
                        if epoch:
                            for s in sched:s.step()
                    torch.save({'model':model.state_dict(),'epoch':args.epochs},run_dir/'final_checkpoint.pt')
                    status={'status':'completed'}
                except Exception as exc:
                    status={'status':'failed','error':str(exc)};failures.append(dict(optimizer=name,lr=lr,seed=seed,**status))
                finally:log.close()
                (run_dir/'status.json').write_text(json.dumps(status,indent=2))
                del model,opts,sched
    write_csv(root/'all_epochs.csv',rows)
    if rows:
        tables(root,rows,dataset)
        summarize_curves(root,rows,['train_loss','train_L0','train_L1','train_S0_accuracy','train_S1_accuracy','test_S0_accuracy','test_S1_accuracy'])
    (root/'status.json').write_text(json.dumps({'status':'failed' if failures else 'completed','failures':failures},indent=2))
    if failures:raise SystemExit('Some sweep runs failed; see status.json. No failed setting was silently removed.')
