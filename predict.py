"""Batch prediction with unchanged, archived cross-validation models."""
import argparse,csv,json
from pathlib import Path
from src.pipeline import read_sequences,predict
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--sequence-column',default='sequence')
    p.add_argument('--score-rule',choices=['raw_native','raw05','center05'],default='raw_native')
    p.add_argument('--embedding-cache');p.add_argument('--device',default='auto');p.add_argument('--force-fresh-embeddings',action='store_true')
    a=p.parse_args();_,sequences=read_sequences(a.input,a.sequence_column)
    rows=predict(sequences,a.score_rule,a.embedding_cache,a.device,a.force_fresh_embeddings)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(dict(rows=len(rows),output=str(out),model_type='CV_ensemble',score_rule=a.score_rule)))
if __name__=='__main__':main()

