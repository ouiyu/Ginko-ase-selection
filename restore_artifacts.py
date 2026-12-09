"""Restore only manifest-listed inference artifacts from independent archive ZIPs."""
import argparse, hashlib, json, os, tempfile, zipfile
from pathlib import Path, PurePosixPath

ROOT=Path(__file__).resolve().parent

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive-dir',type=Path,required=True);a=p.parse_args()
    manifest=[r for r in json.loads((ROOT/'checkpoints/ARTIFACTS.json').read_text(encoding='utf8')) if r['kind']!='CV_bundle']
    archives=list(a.archive_dir.glob('*.zip'))
    if not archives:raise FileNotFoundError('No archive ZIPs found')
    lookup={};handles=[]
    try:
        for archive in sorted(archives):
            z=zipfile.ZipFile(archive);handles.append(z)
            for info in z.infolist():
                parts=PurePosixPath(info.filename).parts
                if len(parts)<2 or '..' in parts or info.is_dir():continue
                relative='/'.join(parts[1:]);lookup.setdefault(relative,[]).append((z,info))
        for entry in manifest:
            dest=(ROOT/entry['path']).resolve()
            if not dest.is_relative_to(ROOT):raise ValueError('Unsafe destination')
            if dest.exists():
                if digest(dest)!=entry['sha256']:raise ValueError('Conflicting existing artifact: '+entry['path'])
                print('verified',entry['path']);continue
            candidates=lookup.get(entry['archive_path'],[])
            if not candidates:raise FileNotFoundError('Missing archive member: '+entry['archive_path'])
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
                temporary=Path(f.name)
                try:
                    with candidates[0][0].open(candidates[0][1]) as source:
                        for block in iter(lambda:source.read(4*1024*1024),b''):f.write(block)
                    f.flush()
                except BaseException:
                    f.close();temporary.unlink(missing_ok=True);raise
            try:
                if digest(temporary)!=entry['sha256']:raise ValueError('SHA256 mismatch: '+entry['path'])
                temporary.rename(dest)
            finally:temporary.unlink(missing_ok=True)
            print('restored',entry['path'])
    finally:
        for z in handles:z.close()

if __name__=='__main__':main()
