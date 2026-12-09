"""Optional explicit branch refitting; never run during archive construction.

Original run_nested/train_controlled snapshots remain the historical authority.
This portable adapter consumes an explicit split and writes a NEW output folder.
It does not select deployment fusion parameters or claim validated full-data V2.
"""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
from src.pipeline import read_sequences,embeddings,chemicals
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True);p.add_argument('--splits',required=True);p.add_argument('--outer-fold',required=True,type=int,choices=range(5))
    p.add_argument('--embedding-cache');p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=42,choices=[42,2025,2026]);p.add_argument('--device',default='cpu')
    a=p.parse_args();dest=Path(a.output)
    if dest.exists():raise FileExistsError('Use a new output directory; existing weights are never overwritten')
    import torch,joblib
    from torch import nn
    from sklearn.preprocessing import StandardScaler
    from lightgbm import LGBMClassifier
    rows,seq=read_sequences(a.input)
    with Path(a.splits).open(encoding='utf-8-sig',newline='') as f:split={r['sequence']:int(r['outer_fold']) for r in csv.DictReader(f)}
    if not set(seq)<=set(split):raise ValueError('Missing sequence assignments')
    ix=np.array([i for i,s in enumerate(seq) if split[s]!=a.outer_fold]);hold=np.array([i for i,s in enumerate(seq) if split[s]==a.outer_fold])
    y=np.array([int(r['label']) for r in rows]);assert set(y[ix])=={0,1}
    if len(set(seq)) != len(seq): raise ValueError('Duplicate training sequences')
    if len(hold)==0 or len(ix)==0: raise ValueError('Empty training or held-out fold')
    x=embeddings(seq,cache=a.embedding_cache,device=a.device);c=chemicals(seq);sx=StandardScaler().fit(x[ix])
    cc=c[ix].copy();cc[:,:4096]=np.log1p(cc[:,:4096]);sc=StandardScaler().fit(cc)
    torch.set_num_threads(1);torch.manual_seed(a.seed);np.random.seed(a.seed)
    class Net(nn.Module):
        def __init__(self):
            super().__init__();self.shared=nn.Sequential(nn.Linear(1024,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.4),nn.Linear(256,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.4))
            self.heads=nn.ModuleList([nn.Linear(128,1) for _ in range(3)])
            self.heads=nn.ModuleList([self.heads[0]])
        def forward(self,x):return self.heads[0](self.shared(x)).squeeze(1)
    net=Net();optimizer=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.02)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=25)
    tx=torch.tensor(sx.transform(x[ix]),dtype=torch.float32);ty=torch.tensor(y[ix],dtype=torch.float32);history=[]
    for epoch in range(25):
        net.train();losses=[]
        for pos in torch.randperm(len(ix)).split(64):
            loss=nn.functional.binary_cross_entropy_with_logits(net(tx[pos]),ty[pos]);optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
        scheduler.step();history.append(dict(epoch=epoch+1,loss=float(np.mean(losses))))
    model=LGBMClassifier(n_estimators=250,learning_rate=.03,max_depth=4,num_leaves=12,min_child_samples=15,subsample=.8,colsample_bytree=.5,reg_alpha=1.,reg_lambda=5.,random_state=a.seed,verbosity=-1,n_jobs=1)
    model.fit(c[ix],y[ix]);dest.mkdir(parents=True)
    torch.save(dict(state=net.state_dict(),input_dim=1024,joint=False,active=(0,),tasks=('np',),lambdas=(0.,0.),sx_mean=sx.mean_,sx_scale=sx.scale_,sc_mean=sc.mean_,sc_scale=sc.scale_,epochs=25,seed=a.seed,artifact_type='new_outer_fold_refit'),dest/'checkpoint.pt')
    joblib.dump(model,dest/'np.joblib')
    (dest/'training_record.json').write_text(json.dumps(dict(seed=a.seed,outer_fold=a.outer_fold,train_n=len(ix),heldout_n=len(hold),history=history,not_a_validated_full_data_deployment_model=True),indent=2))
if __name__=='__main__':main()
