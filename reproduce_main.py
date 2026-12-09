"""Unified locked 5x3 nested final-model training, selection and OOF evaluation.

check: validate inputs only; replay: recalculate from saved branch probabilities;
train: fit 120 branches using the locked 20 partitions and three seeds.
"""
import argparse,csv,json,subprocess,sys,hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def inputs():
    rows=read(ROOT/'data/NP_1360.csv');matched={r['sequence'] for r in read(ROOT/'data/NP_730_members.csv')}
    assert len(rows)==len({r['sequence'] for r in rows})==1360
    assert sum(int(r['label']) for r in rows)==726 and len(matched)==730
    assert matched<={r['sequence'] for r in rows}
    assignments=[]
    for outer in range(5):
        assigned=read(ROOT/f'splits/current_V2/inner{outer}.csv');held=[r for r in rows if int(r['outer_fold'])==outer]
        assert {r['sequence'] for r in assigned}=={r['sequence'] for r in rows if int(r['outer_fold'])!=outer}
        ref={r['sequence']:r for r in rows}
        assert len(assigned)==len({r['sequence'] for r in assigned})
        assert {int(r['inner_fold']) for r in assigned}=={0,1,2}
        assert all(r['cluster_id']==ref[r['sequence']]['cluster_id'] and r['label']==ref[r['sequence']]['label'] for r in assigned)
        assert not {r['cluster_id'] for r in assigned}&{r['cluster_id'] for r in held}
        for inner in range(3):
            fit=[r for r in assigned if int(r['inner_fold'])!=inner];val=[r for r in assigned if int(r['inner_fold'])==inner]
            assert fit and val and not {r['cluster_id'] for r in fit}&{r['cluster_id'] for r in val}
        assignments.append(assigned)
    return rows,matched,assignments

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['check','replay','train'],default='check')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--feature-cache',type=Path)
    parser.add_argument('--device',default='auto',help='encoder device; classifier training uses the original CPU recipe')
    a=parser.parse_args();rows,matched,assignments=inputs()
    if a.output.exists():raise FileExistsError('Use a new output directory; saved experiments will not be overwritten')
    a.output.mkdir(parents=True)
    plan=dict(mode=a.mode,outer_folds=5,inner_folds=3,seeds=[42,2025,2026],partitions=20,neural_fits=60,chemical_fits=60,epochs=25,chemical_alpha_grid='0.1 to 0.9, step 0.1, per length band',calibration='training-side inner OOF, fixed730 members, equal total class weights',strict_oof=True,auxiliary_tasks=False)
    (a.output/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf8')
    if a.mode=='check':print(json.dumps(plan,indent=2));return
    import numpy as np
    from src.main_protocol import SEEDS,BANDS,group,select_inner,center_intercept,fit_partition,logit
    features=lookup=None
    if a.mode=='train':
        from src.pipeline import fresh_embeddings,chemicals
        seq=[r['sequence'] for r in rows]
        if a.feature_cache:
            with np.load(a.feature_cache,allow_pickle=False) as z:features={k:z[k].copy() for k in ('sequences','embeddings','chemical')}
        else:
            features=dict(sequences=np.array(seq),embeddings=fresh_embeddings(seq,a.device),chemical=chemicals(seq))
            np.savez_compressed(a.output/'features.npz',**features)
        lookup={str(s):i for i,s in enumerate(features['sequences'])}
        assert len(lookup)==len(features['sequences']) and set(seq)<=set(lookup)
        assert features['embeddings'].shape==(len(lookup),1024) and features['chemical'].shape==(len(lookup),4104)
    frozen=json.loads((ROOT/'configs/final_model.json').read_text(encoding='utf8'))
    scored=[];selections=[];cfg=json.loads(json.dumps(frozen));cfg['feature_cache']='features.npz'
    for outer,assigned in enumerate(assignments):
        folder=a.output/f'outer{outer}';folder.mkdir()
        if a.mode=='replay':
            inner_rows=read(ROOT/f'data/reproduction/inner{outer}.csv')
            outer_rows=read(ROOT/f'data/reproduction/outer{outer}.csv')
            assert {r['sequence'] for r in inner_rows}=={r['sequence'] for r in assigned}
            expected_inner={r['sequence']:r for r in assigned}
            assert all(r['label']==expected_inner[r['sequence']]['label'] and r['inner_fold']==expected_inner[r['sequence']]['inner_fold'] and r['cluster_id']==expected_inner[r['sequence']]['cluster_id'] for r in inner_rows)
        else:
            scores={}
            for inner in range(3):
                fitting=[r for r in assigned if int(r['inner_fold'])!=inner];query=[r for r in assigned if int(r['inner_fold'])==inner]
                seqs=[];chems=[]
                for seed in SEEDS:
                    ps,pc=fit_partition(fitting,query,features,lookup,seed,folder/f'inner{inner}'/str(seed));seqs.append(ps);chems.append(pc)
                for i,r in enumerate(query):scores[r['sequence']]=dict(r,p_seq=float(np.mean(seqs,axis=0)[i]),p_chem=float(np.mean(chems,axis=0)[i]))
            inner_rows=[scores[r['sequence']] for r in assigned]
            fitting=[r for r in rows if int(r['outer_fold'])!=outer];query=[r for r in rows if int(r['outer_fold'])==outer]
            seqs=[];chems=[]
            for seed in SEEDS:
                modeldir=folder/'outer'/str(seed)
                ps,pc=fit_partition(fitting,query,features,lookup,seed,modeldir);seqs.append(ps);chems.append(pc)
                cfg['folds'][outer]['sequence_models'][str(seed)]=(modeldir/'checkpoint.pt').relative_to(a.output).as_posix()
                cfg['folds'][outer]['chemical_models'][str(seed)]=(modeldir/'np.joblib').relative_to(a.output).as_posix()
            outer_rows=[dict(r,p_seq=float(np.mean(seqs,axis=0)[i]),p_chem=float(np.mean(chems,axis=0)[i])) for i,r in enumerate(query)]
        held={r['sequence'] for r in rows if int(r['outer_fold'])==outer}
        assert {r['sequence'] for r in outer_rows}==held
        assert not held&{r['sequence'] for r in inner_rows}
        chosen=select_inner(inner_rows)
        centers=[center_intercept(inner_rows,matched,chosen['alpha_chemical'],band) for band in range(3)]
        entry=dict(outer_fold=outer,**chosen,centering_intercepts=centers)
        # Parameters are frozen to disk before evaluating this outer fold.
        (folder/'selection.json').write_text(json.dumps(entry,indent=2),encoding='utf8');selections.append(entry)
        cfg['folds'][outer].update(alpha_chemical=chosen['alpha_chemical'],raw_native_threshold=chosen['threshold'],centering_intercepts=centers)
        if a.mode=='replay':
            ref=frozen['folds'][outer]
            np.testing.assert_allclose(chosen['alpha_chemical'],ref['alpha_chemical'],atol=0,rtol=0)
            np.testing.assert_allclose(chosen['threshold'],ref['raw_native_threshold'],atol=1e-12,rtol=0)
            np.testing.assert_allclose(centers,ref['centering_intercepts'],atol=1e-12,rtol=0)
        write(folder/'inner_oof.csv',inner_rows)
        for r in outer_rows:
            j=group(r['length']);alpha=chosen['alpha_chemical'][j];raw=alpha*float(r['p_chem'])+(1-alpha)*float(r['p_seq'])
            centered=float(1/(1+np.exp(-(logit(raw)+centers[j]))))
            for rule,p,t in [('raw_native',raw,chosen['threshold']),('raw05',raw,.5),('center05',centered,.5)]:
                scored.append(dict(sequence=r['sequence'],label=r['label'],length=r['length'],cluster_id=r['cluster_id'],fold=outer,model='V2',method='V2_'+rule,score_rule=rule,length_band=BANDS[j],p=p,threshold=t,pred=int(p>=t),p_raw=raw,p_center=centered,centering_intercept=centers[j],raw_native_threshold=chosen['threshold'],alpha_chem=alpha,is_matched730=int(r['sequence'] in matched)))
        print('completed',a.mode,'outer fold',outer,flush=True)
    write(a.output/'V2_scored_oof.csv',scored)
    (a.output/'selected_parameters.json').write_text(json.dumps(selections,indent=2),encoding='utf8')
    (a.output/'final_model.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
    subprocess.run([sys.executable,str(ROOT/'evaluate.py'),'--input',str(a.output/'V2_scored_oof.csv'),'--output',str(a.output/'evaluation')],check=True)
    (a.output/'COMPLETE.json').write_text(json.dumps(dict(status='passed',mode=a.mode,models_trained=120 if a.mode=='train' else 0,original_experiments_modified=False),indent=2),encoding='utf8')

if __name__=='__main__':main()
