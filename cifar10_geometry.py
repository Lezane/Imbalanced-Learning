import copy
from types import SimpleNamespace
import torch
from engine.common import budget, output
from engine import config, geometry as g

def main():
    duration=budget(50,'ResNet-10/CIFAR-10 raw-gradient geometry, three fixed seeds')
    from engine.data.cifar import get_cifar10_dataloaders
    from engine.models.cifar import get_cifar10_model
    a=SimpleNamespace(epochs=duration.epochs,batch_size=128,eval_batch_size=128,
        svd_device='auto',support_atol=0.,support_rtol=1e-6,rank_atol=0.,rank_rtol=None,
        adam_eps=1e-8,adam_lr=.001,adam_wd=.001,sgd_lr=.05,sgd_wd=.001,
        muon_lr=.02,muon_aux_lr=.001,muon_aux_wd=.01,diagnostic_every=1,run_arch='resnet10')
    root=output('cifar10_geometry',dict(**vars(a),seeds=(40,41,42)));histories={}
    for seed in (40,41,42):
        g.seed_all(seed)
        train,_,test=get_cifar10_dataloaders(128,95.,seed)
        g.seed_all(seed)
        base=get_cifar10_model('resnet10','cpu')
        config.initialize_weights(base,num_classes=9)
        a.run_seed=seed
        for name in ('AdamW','SGD','Muon'):
            run=root/name/f'seed_{seed}';run.mkdir(parents=True)
            model=copy.deepcopy(base).to(config.DEVICE)
            history=g.fit(model,train.dataset,test.dataset,name,a,run)
            histories.setdefault(('resnet10',name),[]).append(history)
            del model
    g.summarize(root,histories)
    # Table 12: full-gradient diagnostics at every fifth epoch; retain every epoch separately.
    import pandas as pd
    frame=pd.read_csv(root/'epoch_summary.csv')
    frame[(frame.epoch>0)&(frame.epoch%5==0)].to_csv(root/'table12_full_gradient.csv',index=False)

if __name__=='__main__': main()
