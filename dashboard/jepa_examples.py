"""Publish untouched central LR crops for the D-arm context control."""
from pathlib import Path
import hashlib, json
import cv2
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from sr_data import MAN,ROOT,require
import csv

def main():
    out=Path(__file__).resolve().parent/'dist'/'samples'
    with (MAN/'valid_x4.csv').open(encoding='utf-8-sig') as f:
        valid=list(csv.DictReader(f))
    samples=json.loads((out/'index.json').read_text(encoding='utf8'))
    manifest=[]
    for s in samples:
        n=int(s['id'])-801
        group_start=n//4*4
        ids=[]
        for k in [n,group_start+(n-1)%4]:
            r=valid[k]
            require(r['split']=='valid' and int(r['id'])==801+k,'alignment')
            raw=(ROOT/r['lr']).read_bytes()
            require(hashlib.sha256(raw).hexdigest()==r['lr_sha256'],'file')
            lr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            i,j=[(v-64)//2 for v in lr.shape[:2]]
            view=lr[i:i+64,j:j+64]
            path=out/('context_'+r['id']+'.png')
            path.write_bytes(cv2.imencode('.png',view)[1].tobytes())
            require(np.array_equal(view,cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)),path)
            ids.append(r['id'])
        manifest.append(dict(id=ids[0],swap=ids[1],title=s['title']))
    print([(m['id'],m['swap']) for m in manifest])
    (out/'context.json').write_text(json.dumps(manifest,ensure_ascii=False),encoding='utf8')

if __name__=='__main__':main()
