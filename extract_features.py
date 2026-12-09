"""Generate correctly ordered frozen ProtT5 and raw chemistry features."""
import argparse
from pathlib import Path
import numpy as np
from src.pipeline import read_sequences,embeddings,chemicals
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='auto');p.add_argument('--force-fresh-embeddings',action='store_true');a=p.parse_args()
    _,seq=read_sequences(a.input)
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,sequences=np.array(seq),embeddings=embeddings(seq,device=a.device,force_fresh=a.force_fresh_embeddings),chemical=chemicals(seq))
if __name__=='__main__':main()
