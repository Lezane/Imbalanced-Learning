import gc
import json
import os
import math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from . import config as cfg
from .model import SimpleGPT
from .optimizer import configure_adamw,configure_sgd,configure_muon
from ..geometry import seed_all, CSVLog
from ..common import budget, output, write_csv, summarize_curves, ROOT

# Paper Table 17: effective batch 512, 16 accumulation steps => microbatch 32.
MICROBATCH=32
ACCUMULATION=16
BETAS=(.9,.999)

def optimizer(name,model,lr):
    if name=='AdamW':return configure_adamw(model,.01,lr,BETAS,1e-8)
    if name=='SGD':return configure_sgd(model,lr,.9)
    return configure_muon(model,muon_lr=lr,muon_momentum=.95,adamw_lr=.0005,
        adamw_betas=BETAS,adamw_eps=1e-8,adamw_wd=.01)

def run(name,lr,seed,args,train_file,tok,major,minor,run_dir, dataset_class=None):
    if dataset_class is None:
        from .dataset import BPEWikiTextDataset
        dataset_class = BPEWikiTextDataset
    seed_all(seed);device=cfg.DEVICE
    loader=DataLoader(dataset_class(train_file,tok,1024),batch_size=MICROBATCH,num_workers=0,
        generator=torch.Generator().manual_seed(seed))
    model=SimpleGPT(tok.get_vocab_size(),768,12,12).to(device)
    opt=optimizer(name,model,lr);model.train()
    major,minor=major.to(device),minor.to(device)
    log=CSVLog(run_dir/'updates.csv');rows=[];step=0;passes=0;tokens=0
    totals=torch.zeros((3,3),dtype=torch.float64,device=device)
    iterator=iter(loader);window_start=1
    try:
        while args.steps is None or step<args.steps:
            opt.zero_grad();count=0;seen_micro=0;finished=False
            # Sum gradients then divide by the actual number of target tokens.
            for micro in range(ACCUMULATION):
                try: x,y=next(iterator)
                except StopIteration:
                    passes+=1
                    if args.epochs is not None and passes>=args.epochs:
                        finished=True;break
                    iterator=iter(loader)
                    try:x,y=next(iterator)
                    except StopIteration:raise ValueError('Corpus contains no complete sequences')
                x,y=x.to(device),y.to(device)
                logits=model(x).reshape(-1,tok.get_vocab_size());y=y.reshape(-1)
                losses=F.cross_entropy(logits,y,reduction='none')
                if not torch.isfinite(losses).all():raise FloatingPointError(f'Non-finite loss at step {step+1}')
                losses.sum().backward();count+=y.numel();tokens+=y.numel();seen_micro+=1
                with torch.no_grad():
                    pred=logits.argmax(-1)
                    for g,mask in enumerate((torch.ones_like(y,dtype=torch.bool),minor[y],major[y])):
                        totals[g,0]+=losses[mask].double().sum()
                        totals[g,1]+=mask.sum()
                        totals[g,2]+=(pred[mask]==y[mask]).sum()
                del x,y,logits,losses
            if count:
                for p in model.parameters():
                    if p.grad is not None:p.grad.div_(count)
                opt.step();step+=1
            if count and (step%args.log_every==0 or step==args.steps or finished):
                row=dict(optimizer=name,lr=lr,seed=seed,step=step,window_start=window_start,
                    completed_corpus_passes=passes,tokens_seen=tokens)
                for label,(s,n,c) in zip(('total','L0','L1'),totals.cpu().tolist()):
                    row[label+'_loss']=s/n if n else None
                    row[label+'_accuracy']=100*c/n if n else None
                    row[label+'_tokens']=int(n)
                log.write(row);rows.append(row);totals.zero_();window_start=step+1
                print(f'{name} lr={lr:g} seed={seed} update={step}: L0={row["L0_loss"]}, L1={row["L1_loss"]}',flush=True)
            if finished:break
        # Exact-pass boundary can be discovered with an empty accumulation group.
        if totals[:,1].sum()>0:
            row=dict(optimizer=name,lr=lr,seed=seed,step=step,window_start=window_start,completed_corpus_passes=passes,tokens_seen=tokens)
            for label,(s,n,c) in zip(('total','L0','L1'),totals.cpu().tolist()):
                row.update({label+'_loss':s/n if n else None,label+'_accuracy':100*c/n if n else None,label+'_tokens':int(n)})
            log.write(row);rows.append(row)
        torch.save({'model':model.state_dict(),'step':step,'seed':seed},run_dir/'final_checkpoint.pt')
    finally:log.close()
    return rows

def main(additional=False):
    args=budget(200 if additional else 2000,'SmallGPT2 on WikiText-103, fixed paper settings',language=True)
    from .dataset import download_wikitext103, train_bpe_model, build_frequency_groups
    args.log_every=20 if additional else 50
    experiments=[('SGD',lr,s) for lr in (.01,.04) for s in (40,41,42)] if additional else [(n,lr,43) for n,lr in [('AdamW',.0005),('SGD',.02),('Muon',.02)]]
    root=output('gpt2_sgd_random' if additional else 'gpt2_comparison',dict(duration=vars(args),
        runs=experiments,microbatch=MICROBATCH,accumulation=ACCUMULATION,effective_batch=512,
        betas=BETAS,sequence_length=1024,model='uploaded SimpleGPT 12 layers,12 heads,768 width',
        metric='token-weighted training-window group conditional CE; dropout active',baseline='unavailable: raw losses only'))
    cache=ROOT/'dataset_cache'/'language';cache.mkdir(parents=True,exist_ok=True)
    old=os.getcwd();rows=[];failures=[]
    try:
        os.chdir(cache)
        train_file=download_wikitext103();tok=train_bpe_model(train_file)
        counts,major,minor=build_frequency_groups(train_file,tok,.95)
        tok.save(str(root/'tokenizer.json'))
        torch.save(dict(counts=counts,major=major,minor=minor),root/'frequency_groups.pt')
        for name,lr,seed in experiments:
            folder=root/f'{name}_lr_{lr:g}_seed_{seed}';folder.mkdir()
            try:
                rows.extend(run(name,lr,seed,args,train_file,tok,major,minor,folder))
                status={'status':'completed'}
            except Exception as exc:
                status={'status':'failed','error':str(exc)};failures.append(dict(optimizer=name,lr=lr,seed=seed,**status))
            (folder/'status.json').write_text(json.dumps(status,indent=2))
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
    finally:os.chdir(old)
    write_csv(root/'all_updates.csv',rows)
    if rows:summarize_curves(root,rows,['total_loss','L0_loss','L1_loss'],x='step')
    (root/'status.json').write_text(json.dumps({'status':'failed' if failures else 'completed','failures':failures},indent=2))
    if failures:raise SystemExit('Some language runs failed; see status.json')
