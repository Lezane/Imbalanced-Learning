import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from .common import budget, output, write_csv, ROOT
from .linear_data import load_year_prediction_msd, load_superconductivity, preprocess_data, get_minority_indices


def entry(H,b,psi,lr,D,steps,sign=False):
    theta=np.zeros_like(b)
    for t in range(steps+1):
        g=H@theta-b
        norm=float(np.linalg.norm(g))
        lhs=float(np.abs(g).sum()) if sign else norm
        factor=np.sqrt(np.count_nonzero(g)) if sign else 1.
        # Paper's open zone excludes stationary points.
        if norm>0 and lhs<psi*factor*(np.linalg.norm(theta)+D):
            return theta,t,'entered'
        if norm==0:return theta,None,'stationary_without_observed_entry'
        if t<steps:theta-=lr*(np.sign(g) if sign else g)
    return theta,None,'right_censored'


def run_dataset(X,y,name,steps,root):
    # Deterministic full PCA, float64 for entry and loss comparisons.
    X,y=preprocess_data(X.astype(np.float64),y.astype(np.float64))
    rows=[]; pairs=[]
    for alpha in (10,30,50,70,100):
        d=max(1,int(alpha/100*X.shape[1]))
        Z=PCA(n_components=d,svd_solver='full').fit_transform(X)
        H=Z.T@Z;b=Z.T@y;constant=.5*y@y
        lam=max(1e-5,float(np.linalg.eigvalsh(H)[-1]))
        star=np.linalg.pinv(H)@b
        for k in (3,5,10,20):
            idx=get_minority_indices(X,k);Z0=Z[idx];y0=y[idx]
            H0=Z0.T@Z0;b0=Z0.T@y0;c0=.5*y0@y0
            psi=max(0.,float(np.linalg.eigvalsh(H0)[-1]))
            for D in (.1,.3,1.):
                for factor in (100,300,1000):
                    lr=1/(factor*lam)
                    setting=dict(dataset=name,alpha=alpha,d=d,k=k,D=D,eta_factor=factor,lr=lr,psi=psi)
                    values={}
                    for opt in ('GD','SD'):
                        theta,t,status=entry(H,b,psi,lr,D,steps,sign=opt=='SD')
                        L=float(.5*theta@H@theta-b@theta+constant)
                        L0=float(.5*theta@H0@theta-b0@theta+c0)
                        vals=dict(L=L,L0=L0,grad_norm=float(np.linalg.norm(H@theta-b)),
                            minority_grad_norm=float(np.linalg.norm(H0@theta-b0)),theta_norm=float(np.linalg.norm(theta)),
                            L_gap=float(.5*(theta-star)@H@(theta-star)),
                            L0_gap=float(.5*theta@H0@theta-b0@theta-(.5*star@H0@star-b0@star)))
                        rows.append(dict(**setting,optimizer=opt,status=status,entry_updates=t,
                            entry_time=None if t is None else lr*t,
                            notebook_one_based_index=None if t is None else t+1,
                            minority_bound_sufficient=bool(np.linalg.norm(b0)<=psi*D),**vals))
                        values[opt]=(t,status,vals)
                    a,sa,va=values['GD'];btime,sb,vb=values['SD']
                    pair=dict(**setting,valid_pair=sa==sb=='entered',ratio=None)
                    if pair['valid_pair']:
                        pair['ratio']=a/btime if btime and a>0 else None
                        for metric in ('L','L0','grad_norm','minority_grad_norm','theta_norm'):
                            pair['delta_'+metric]=vb[metric]-va[metric]
                            denom=vb[metric]+va[metric]
                            pair['relative_'+metric]=2*(vb[metric]-va[metric])/denom if denom else None
                    pairs.append(pair)
        print(f'{name} PCA={alpha}% complete',flush=True)
        write_csv(root/(name+'_entries.csv'),rows)
        write_csv(root/(name+'_paired.csv'),pairs)
    plot(root,name,pairs)


def plot(root,name,pairs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df=pd.DataFrame(pairs);fits=[]
    fig,axes=plt.subplots(3,3,figsize=(13,10))
    for i,D in enumerate((.1,.3,1.)):
        for j,c in enumerate((100,300,1000)):
            group=df[(df.D==D)&(df.eta_factor==c)&df.ratio.notna()&(df.psi>0)]
            ax=axes[i,j];ax.set(title=f'D={D}, η=1/({c} λmax)',xlabel='log ψ',ylabel='log entry-time ratio')
            if len(group):
                ax.scatter(np.log(group.psi),np.log(group.ratio),c=group.d)
            design=np.column_stack([np.ones(len(group)),np.log(group.d),np.log(group.psi)])
            if len(group)>=3 and np.linalg.matrix_rank(design)==3:
                coef=np.linalg.lstsq(design,np.log(group.ratio),rcond=None)[0]
                fits.append(dict(D=D,eta_factor=c,n_pairs=len(group),intercept=coef[0],log_d=coef[1],log_psi=coef[2]))
            else:
                fits.append(dict(D=D,eta_factor=c,n_pairs=len(group),status='insufficient uncensored positive-time pairs'))
    fig.tight_layout();fig.savefig(root/(name+'_entry_ratios.png'),dpi=160);plt.close(fig)
    write_csv(root/(name+'_scaling_fits.csv'),fits)
    valid=df[df.valid_pair].copy();summary=[]
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for ax,metric in zip(axes.flat,('L','L0','grad_norm','minority_grad_norm')):
        col='relative_'+metric
        v=valid[col].dropna() if col in valid else pd.Series(dtype=float)
        summary.append(dict(metric=metric,n_pairs=len(v),mean_relative_difference=v.mean() if len(v) else None,
            percent_SD_greater=100*(v>0).mean() if len(v) else None))
        ax.scatter(range(len(v)),v,s=8);ax.axhline(0,color='black',lw=.5)
        ax.set(title=metric,xlabel='paired configuration',ylabel='2(SD−GD)/(SD+GD)')
    fig.tight_layout();fig.savefig(root/(name+'_paired_differences.png'),dpi=160);plt.close(fig)
    write_csv(root/(name+'_table8.csv'),summary)


def main():
    args=budget(100000,'GD/sign descent entry times. --epochs is the maximum number of full-gradient updates.')
    root=output('linear_regression',dict(max_updates=args.epochs,k=[3,5,10,20],alpha=[10,30,50,70,100],
        D=[.1,.3,1.],eta_factors=[100,300,1000],dtype='float64',PCA='full'))
    cache=ROOT/'dataset_cache'/'linear';cache.mkdir(parents=True,exist_ok=True)
    old=os.getcwd()
    try:
        os.chdir(cache)
        for name,load in [('YearPredictionMSD',load_year_prediction_msd),('Superconductivity',load_superconductivity)]:
            X,y=load();run_dataset(X,y,name,args.epochs,root)
    finally:os.chdir(old)
