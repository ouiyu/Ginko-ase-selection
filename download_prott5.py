"""Download the pinned official Rostlab encoder and verify historical SHA256."""
import argparse, hashlib, json, urllib.request, tempfile, os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REPO='Rostlab/prot_t5_xl_half_uniref50-enc'
REVISION='94a6abc029ae13029317b140b7424e012bf8dfbf'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(4*1024*1024),b''):h.update(data)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args()
    records=[r for r in json.loads((ROOT/'checkpoints/ARTIFACTS.json').read_text(encoding='utf8')) if r['kind']=='encoder']
    for r in records:
        dest=ROOT/r['path'];url=f'https://huggingface.co/{REPO}/resolve/{REVISION}/{dest.name}'
        if dest.is_file():
            if sha(dest)!=r['sha256']:raise ValueError('Existing encoder file differs: '+r['path'])
            print('verified',r['path']);continue
        if a.verify_only:raise FileNotFoundError(r['path'])
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
            temporary=Path(f.name)
            try:
                request=urllib.request.Request(url,headers={'User-Agent':'LA-DF-V2-reproduction'})
                with urllib.request.urlopen(request,timeout=120) as response:
                    for data in iter(lambda:response.read(4*1024*1024),b''):f.write(data)
            except BaseException:
                f.close();temporary.unlink(missing_ok=True);raise
        try:
            if sha(temporary)!=r['sha256']:raise ValueError('Official file SHA256 differs from the recorded encoder: '+dest.name)
            temporary.rename(dest)
        finally:temporary.unlink(missing_ok=True)
        print('downloaded and verified',r['path'])

if __name__=='__main__':main()
