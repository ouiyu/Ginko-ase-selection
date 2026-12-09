"""Recalculate preserved strict OOF predictions; never use CV ensemble inference."""
import argparse, csv, json, math, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def metrics(rows):
    n=len(rows); y=[int(r['label']) for r in rows]; p=[float(r['p']) for r in rows]; z=[int(r['pred']) for r in rows]
    tp=sum(a==b==1 for a,b in zip(y,z)); tn=sum(a==b==0 for a,b in zip(y,z))
    fp=sum(a==0 and b==1 for a,b in zip(y,z)); fn=sum(a==1 and b==0 for a,b in zip(y,z))
    div=lambda a,b:a/b if b else float('nan')
    positive=sum(y); negative=n-positive
    groups={}
    for label,score in zip(y,p):
        g=groups.setdefault(score,[0,0]);g[0]+=label;g[1]+=1-label
    lower_negative=0; area=0
    for score,(pos,neg) in sorted(groups.items()):
        area+=pos*(lower_negative+.5*neg);lower_negative+=neg
    cp=cn=0;ap=0
    for score,(pos,neg) in sorted(groups.items(),reverse=True):
        cp+=pos;cn+=neg;ap+=pos*cp/(cp+cn)
    den=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    recall=div(tp,tp+fn);specificity=div(tn,tn+fp)
    clipped=[max(1e-15,min(1-1e-15,x)) for x in p]
    return dict(n=n,positive=positive,negative=negative,accuracy=div(tp+tn,n),precision=tp/(tp+fp) if tp+fp else 0.,recall=recall,sensitivity=recall,specificity=specificity,balanced_accuracy=(recall+specificity)/2,F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,MCC=(tp*tn-fp*fn)/den if den else 0.,AUROC=div(area,positive*negative),AP=div(ap,positive) if positive and negative else float('nan'),NPV=tn/(tn+fn) if tn+fn else 0.,Brier=sum((a-b)**2 for a,b in zip(y,p))/n,LogLoss=-sum(a*math.log(b)+(1-a)*math.log1p(-b) for a,b in zip(y,clipped))/n,TP=tp,TN=tn,FP=fp,FN=fn)

def save(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'results/OOF_predictions/V2_scored_oof.csv')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/evaluation')
    args=parser.parse_args();rows=read(args.input);split={r['sequence']:r for r in read(ROOT/'data/NP_1360.csv')}
    assert len(split)==1360 and sum(int(r['label']) for r in split.values())==726
    for r in rows:
        s=split[r['sequence']]
        assert int(r['fold'])==int(s['outer_fold']) and int(r['label'])==int(s['label'])
        assert r['model']=='V2'
    folds=[];summary=[]
    scopes=['all','2-4','5-8','9-15']+[str(i) for i in range(2,16)]
    for cohort,rule,expected in [('matched730','center05',730),('full1360','raw_native',1360)]:
        selected=[r for r in rows if r['score_rule']==rule and (cohort=='full1360' or r['is_matched730']=='1')]
        assert len(selected)==len({r['sequence'] for r in selected})==expected
        if cohort=='matched730':
            members={r['sequence'] for r in read(ROOT/'data/NP_730_members.csv')}
            assert members=={r['sequence'] for r in selected}
            assert sum(int(r['label']) for r in selected)==365
            assert all(float(r['threshold'])==.5 for r in selected)
        for scope in scopes:
            lo,hi=(2,15) if scope=='all' else tuple(map(int,scope.split('-'))) if '-' in scope else (int(scope),int(scope))
            values=[]
            for fold in range(5):
                part=[r for r in selected if int(r['fold'])==fold and lo<=int(r['length'])<=hi]
                if not part:continue
                v=metrics(part);values.append(v);folds.append(dict(cohort=cohort,score_rule=rule,scope=scope,fold=fold,**v))
            out=dict(cohort=cohort,score_rule=rule,scope=scope)
            for key in values[0]:
                valid=[v[key] for v in values if math.isfinite(v[key])]
                out[key+'_mean']=statistics.mean(valid) if valid else float('nan')
                out[key+'_SD']=statistics.stdev(valid) if len(valid)>1 else float('nan')
                out[key+'_count']=len(valid)
            summary.append(out)
    save(args.output/'fold_metrics.csv',folds);save(args.output/'metrics_summary.csv',summary)
    print(json.dumps([r for r in summary if r['scope']=='all'],indent=2))

if __name__=='__main__':main()
