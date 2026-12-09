"""NP-only final protocol, independent of historical working directories."""
import itertools, math
import numpy as np

SEEDS=(42,2025,2026)
BANDS=('2-4','5-8','9-15')

def group(length):return 0 if int(length)<=4 else 1 if int(length)<=8 else 2

def mcc_counts(tn,fp,fn,tp):
    den=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return np.divide(tp*tn-fp*fn,den,out=np.zeros_like(den,dtype=float),where=den!=0)

def optimize_threshold(y,p,folds):
    # Same midpoints, tolerance and tie breaks as the original tuning.py.
    unique=np.unique(p);mids=(unique[:-1]+unique[1:])/2
    mids=np.where(mids<=unique[:-1],np.nextafter(unique[:-1],unique[1:]),mids)
    thresholds=np.unique(np.r_[0.,.5,1.,mids]);values=[]
    for fold in sorted(set(folds)):
        mask=folds==fold;yy=y[mask];pp=p[mask];order=np.argsort(pp,kind='stable')
        pos=np.r_[0,np.cumsum(yy[order])];low=np.searchsorted(pp[order],thresholds,side='left')
        fn=pos[low].astype(float);tn=low-fn;tp=float(yy.sum())-fn;fp=float((yy==0).sum())-tn
        values.append(mcc_counts(tn,fp,fn,tp))
    mean=np.mean(values,axis=0);best=np.flatnonzero(mean>=mean.max()-1e-12)
    i=min(best,key=lambda j:(abs(thresholds[j]-.5),thresholds[j]))
    brier=float(np.mean([np.mean((p[folds==f]-y[folds==f])**2) for f in sorted(set(folds))]))
    return dict(threshold=float(thresholds[i]),inner_MCC=float(mean[i]),inner_Brier=brier)

def select_inner(rows):
    y=np.array([int(r['label']) for r in rows]);c=np.array([float(r['p_chem']) for r in rows]);s=np.array([float(r['p_seq']) for r in rows])
    g=np.array([group(r['length']) for r in rows]);folds=np.array([int(r['inner_fold']) for r in rows]);candidates=[]
    for alpha in itertools.product(tuple(i/10 for i in range(1,10)),repeat=3):
        a=np.asarray(alpha)[g];p=a*c+(1-a)*s
        candidates.append(dict(alpha_chemical=list(alpha),**optimize_threshold(y,p,folds)))
    def key(r):
        aa=np.asarray(r['alpha_chemical'])
        return (r['inner_MCC'],-r['inner_Brier'],-float(np.ptp(aa)),-abs(r['threshold']-.5),float(aa.mean()),tuple(aa))
    return max(candidates,key=key)

def logit(p):
    p=np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6)
    return np.log(p)-np.log1p(-p)

def center_intercept(rows,matched,alphas,band):
    rows=[r for r in rows if r['sequence'] in matched and group(r['length'])==band]
    y=np.array([int(r['label']) for r in rows]);assert set(y)=={0,1}
    a=alphas[band];p=np.array([a*float(r['p_chem'])+(1-a)*float(r['p_seq']) for r in rows])
    weights=np.where(y==1,.5/(y==1).sum(),.5/(y==0).sum());z=logit(p)
    def gradient(b):return float(np.sum(weights*(1/(1+np.exp(-(z+b)))-y)))
    lo,hi=-50.,50.;assert gradient(lo)<0<gradient(hi)
    for _ in range(100):
        mid=(lo+hi)/2
        if gradient(mid)>0:hi=mid
        else:lo=mid
    return (lo+hi)/2

def fit_partition(fitting,query,features,lookup,seed,dest):
    """Exact fixed 25-epoch NP-only branch recipe; no outer-label selection."""
    import json,torch,joblib
    from torch import nn
    from sklearn.preprocessing import StandardScaler
    from lightgbm import LGBMClassifier
    dest.mkdir(parents=True,exist_ok=False)
    index=np.array([lookup[r['sequence']] for r in fitting]);query_index=np.array([lookup[r['sequence']] for r in query])
    x=features['embeddings'][index];c=features['chemical'][index];qx=features['embeddings'][query_index];qc=features['chemical'][query_index]
    y=np.array([int(r['label']) for r in fitting]);assert set(y)=={0,1}
    sx=StandardScaler().fit(x);cc=c.copy();cc[:,:4096]=np.log1p(cc[:,:4096]);sc=StandardScaler().fit(cc)
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed)
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared=nn.Sequential(nn.Linear(1024,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.4),nn.Linear(256,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.4))
            self.heads=nn.ModuleList([nn.Linear(128,1) for _ in range(3)])
            self.heads=nn.ModuleList([self.heads[0]])
        def forward(self,x):return self.heads[0](self.shared(x)).squeeze(1)
    net=Net();optimizer=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.02)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=25)
    tx=torch.tensor(sx.transform(x),dtype=torch.float32);ty=torch.tensor(y,dtype=torch.float32);history=[]
    for epoch in range(25):
        net.train();losses=[]
        for position in torch.randperm(len(fitting)).split(64):
            loss=(nn.functional.binary_cross_entropy_with_logits(net(tx[position]),ty[position],reduction='none')*torch.ones(len(position))).mean()
            optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
        scheduler.step();history.append(dict(epoch=epoch+1,loss=float(np.mean(losses))))
    ck=dict(state=net.state_dict(),input_dim=1024,joint=False,active=(0,),tasks=('np',),lambdas=(0.,0.),sx_mean=sx.mean_,sx_scale=sx.scale_,sc_mean=sc.mean_,sc_scale=sc.scale_,epochs=25,seed=seed)
    torch.save(ck,dest/'checkpoint.pt');net.eval()
    with torch.inference_mode():
        seq=np.concatenate([net(torch.tensor(sx.transform(qx[i:i+256]),dtype=torch.float32)).sigmoid().numpy() for i in range(0,len(qx),256)])
    model=LGBMClassifier(n_estimators=250,learning_rate=.03,max_depth=4,num_leaves=12,min_child_samples=15,subsample=.8,colsample_bytree=.5,reg_alpha=1.,reg_lambda=5.,random_state=seed,verbosity=-1,n_jobs=1)
    model.fit(c,y);joblib.dump(model,dest/'np.joblib');chem=model.predict_proba(qc)[:,1]
    (dest/'history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
    return seq,chem
