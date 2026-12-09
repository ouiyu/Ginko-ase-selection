"""Portable inference adapter for the archived, unchanged LA-DF V2 CV weights."""
import csv,json,tempfile,os,shutil,io,hashlib
from functools import lru_cache
from pathlib import Path
import numpy as np

ARCHIVE=Path(__file__).resolve().parents[1]
AA=set('ACDEFGHIKLMNPQRSTVWY')
SEEDS=(42,2025,2026)
DESCRIPTORS=['MolWt','MolLogP','TPSA','NumHDonors','NumHAcceptors','NumRotatableBonds','FractionCSP3','FormalCharge']
def config():return json.loads((ARCHIVE/'configs/final_model.json').read_text(encoding='utf8'))
def path(rel):
    p=(ARCHIVE/rel).resolve()
    if not p.is_relative_to(ARCHIVE.resolve()):raise ValueError('Artifact path escapes archive')
    return p

@lru_cache(maxsize=1)
def weight_bundle():
    """Load all original branch bytes; no parameter averaging or refitting."""
    import torch
    filename=path('checkpoints/best.pth')
    if not filename.is_file():return None
    infofile=path('checkpoints/BUNDLE_INFO.json')
    if not infofile.is_file():raise FileNotFoundError('Missing BUNDLE_INFO.json for best.pth')
    info=json.loads(infofile.read_text(encoding='utf8'))
    if hashlib.sha256(filename.read_bytes()).hexdigest()!=info['sha256']:
        raise ValueError('best.pth SHA256 mismatch')
    bundle=torch.load(filename,map_location='cpu',weights_only=True)
    if bundle['format']!='LA_DF_V2_CV_BUNDLE_V1':raise ValueError('Unknown weight bundle format')
    if bundle['config']!=config():raise ValueError('Bundle and repository scientific configuration differ')
    if len(bundle['files'])!=30:raise ValueError('Expected 30 CV branches')
    for name,data in bundle['files'].items():
        if hashlib.sha256(data).hexdigest()!=bundle['file_sha256'][name]:
            raise ValueError('Bundle member SHA256 mismatch: '+name)
    return bundle

def model_source(relative):
    bundle=weight_bundle()
    if bundle is not None:return io.BytesIO(bundle['files'][relative])
    filename=path(relative)
    if not filename.is_file():
        raise FileNotFoundError('Restore checkpoints/best.pth from LA_DF_V2_Final_Weights.zip, or restore the 30 original branches')
    return filename
def read_sequences(filename,column='sequence'):
    with Path(filename).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if column not in (reader.fieldnames or []):raise ValueError('Input requires column: '+column)
        rows=list(reader)
    seq=[r[column].strip().upper() for r in rows]
    for i,s in enumerate(seq,2):
        if not 2<=len(s)<=15 or not set(s)<=AA:raise ValueError(f'Invalid standard 2-15 aa sequence at CSV line {i}')
    if not seq:raise ValueError('Input CSV has no samples')
    return rows,seq
def chemicals(sequences):
    from rdkit import Chem
    from rdkit.Chem import Descriptors,rdFingerprintGenerator
    gens=[rdFingerprintGenerator.GetMorganGenerator(radius=r,fpSize=2048) for r in (2,3)]
    rows=[]
    for seq in sequences:
        m=Chem.MolFromFASTA(seq)
        if m is None:raise ValueError(seq)
        rows.append(np.concatenate([*[g.GetCountFingerprintAsNumPy(m) for g in gens],
          [Descriptors.MolWt(m),Descriptors.MolLogP(m),Descriptors.TPSA(m),Descriptors.NumHDonors(m),
           Descriptors.NumHAcceptors(m),Descriptors.NumRotatableBonds(m),Descriptors.FractionCSP3(m),Chem.GetFormalCharge(m)]]))
    return np.asarray(rows,dtype=np.float32)
def fresh_embeddings(sequences,device='auto',batch_size=16):
    import torch
    from transformers import T5EncoderModel,T5Tokenizer
    device=('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
    cfg=config()
    # Deduplicated storage may place identical tokenizer files elsewhere: recreate
    # a complete temporary Hugging Face directory using the exact file manifest.
    with tempfile.TemporaryDirectory(prefix='ladf_prott5_') as folder:
        for filename,relative in cfg['encoder_files'].items():
            source=path(relative);dest=Path(folder)/filename
            try:os.link(source,dest)
            except OSError:shutil.copy2(source,dest)
        tokenizer=T5Tokenizer.from_pretrained(folder,do_lower_case=False,legacy=False,local_files_only=True)
        model=T5EncoderModel.from_pretrained(folder,torch_dtype=torch.bfloat16,local_files_only=True).to(device).eval()
        embeddings=[]
        with torch.inference_mode():
            for start in range(0,len(sequences),batch_size):
                batch=sequences[start:start+batch_size]
                tokens=tokenizer([' '.join(s) for s in batch],padding=True,truncation=False,return_tensors='pt').to(device)
                hidden=model(**tokens).last_hidden_state.float()
                for i,s in enumerate(batch):
                    assert int(tokens.attention_mask[i].sum())==len(s)+1
                    embeddings.append(hidden[i,:len(s)].mean(0).cpu().numpy())
        return np.asarray(embeddings,dtype=np.float32)
def embeddings(sequences,cache=None,device='auto',force_fresh=False):
    cfg=config();result={}
    cachefile=Path(cache) if cache else path(cfg['feature_cache'])
    if not force_fresh and cachefile.is_file():
        with np.load(cachefile,allow_pickle=False) as z:
            lookup={str(s):i for i,s in enumerate(z['sequences'])}
            need=set(sequences)&set(lookup)
            result.update({s:z['embeddings'][lookup[s]].copy() for s in need})
    missing=list(dict.fromkeys(s for s in sequences if s not in result))
    if missing:result.update(zip(missing,fresh_embeddings(missing,device)))
    return np.asarray([result[s] for s in sequences],dtype=np.float32)
def sequence_scores(checkpoint,x):
    import torch
    from torch import nn
    class SequenceNet(nn.Module):
        def __init__(self,dim):
            super().__init__()
            self.shared=nn.Sequential(nn.Linear(dim,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.4),nn.Linear(256,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.4))
            self.heads=nn.ModuleList([nn.Linear(128,1)])
        def forward(self,x):return self.heads[0](self.shared(x)).sigmoid().squeeze(1)
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert not ck['joint'] and tuple(ck['active'])==(0,) and tuple(ck['lambdas'])==(0.,0.)
    net=SequenceNet(ck['input_dim']).eval();net.load_state_dict(ck['state'],strict=True)
    assert x.shape[1]==ck['input_dim']==1024
    with torch.inference_mode():
        return np.concatenate([net(torch.tensor((x[i:i+256]-ck['sx_mean'])/ck['sx_scale'],dtype=torch.float32)).numpy() for i in range(0,len(x),256)])
def predict(sequences,score_rule='raw_native',cache=None,device='auto',force_fresh=False):
    import torch,joblib
    torch.set_num_threads(2)
    
    if score_rule not in {'raw_native','raw05','center05'}: raise ValueError('Unknown score rule')
    cfg=config();weight_bundle();x=embeddings(sequences,cache,device,force_fresh);c=chemicals(sequences)
    lengths=np.array(list(map(len,sequences)));groups=np.searchsorted([4,8],lengths,side='left')
    branches=[];scores=[];decisions=[];thresholds=[]
    for fold in cfg['folds']:
        ps=np.mean([sequence_scores(model_source(fold['sequence_models'][str(seed)]),x) for seed in SEEDS],axis=0)
        pc=np.mean([joblib.load(model_source(fold['chemical_models'][str(seed)])).predict_proba(c)[:,1] for seed in SEEDS],axis=0)
        alpha=np.array(fold['alpha_chemical'])[groups];raw=alpha*pc+(1-alpha)*ps
        if score_rule=='center05':
            clipped=np.clip(raw,1e-6,1-1e-6);b=np.array(fold['centering_intercepts'])[groups]
            p=1/(1+np.exp(-(np.log(clipped/(1-clipped))+b)));threshold=.5
        else:p=raw;threshold=.5 if score_rule=='raw05' else fold['raw_native_threshold']
        branches.append((ps,pc));scores.append(p);decisions.append(p>=threshold);thresholds.append(threshold)
    mean=np.mean(scores,axis=0);votes=np.sum(decisions,axis=0);rows=[]
    for i,s in enumerate(sequences):
        r=dict(sequence=s,length=int(lengths[i]),length_group=['2-4','5-8','9-15'][groups[i]],
          sequence_score=float(np.mean([b[0][i] for b in branches])),chemical_score=float(np.mean([b[1][i] for b in branches])),
          fusion_score=float(mean[i]),predicted_label=int(votes[i]>=3),positive_fold_votes=int(votes[i]),
          score_rule=score_rule,model_type='five_fold_CV_ensemble',fusion_score_fold_SD=float(np.std(np.array(scores)[:,i],ddof=1)))
        for f in range(5):r.update({f'fold{f}_fusion_score':float(scores[f][i]),f'fold{f}_threshold':float(thresholds[f]),f'fold{f}_label':int(decisions[f][i])})
        rows.append(r)
    return rows

