"""Construct a training cache directly from LR-HR pairs. No teacher files needed."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from train_x4 import get_rows, MAN, read_csv, digest, atomic_json
from x4_compact import OUT, setup
from x4_compact_targets import crops,pack_rgb,S


def main(a):
    setup()
    start=time.monotonic()
    train,valid=get_rows(False)
    manifest=MAN/'train_x4.csv'
    if a.flickr:
        manifest=MAN/'flickr2k_x4_unique.csv'
        train=read_csv(manifest)
    assert all(r['split']=='train' and r['lr'].startswith('train/') for r in train)
    assert set(r['hr_sha256'] for r in train).isdisjoint(r['hr_sha256'] for r in valid)
    folder=OUT/a.name
    folder.mkdir(exist_ok=True)
    n=len(train)*a.repeats
    cfg=dict(name=a.name,dataset=train[0]['dataset'],seed=a.seed,images=len(train),patches=n,
             repeats=a.repeats,patch=S,channels=51,teacher_sha=None,manifest=digest(manifest))
    dest=folder/'pack.npy'
    if (folder/'cache.json').exists():
        old=json.loads((folder/'cache.json').read_text(encoding='utf8'))
        assert old['config']==cfg and old['finished'] and old['sha']==digest(dest)
        print('Reusing',old['sha'])
        return
    positions=[]
    tmp=folder/'pairs.tmp'
    raw=np.lib.format.open_memmap(tmp,mode='w+',dtype='uint8',shape=(n,S,S,51))
    with ThreadPoolExecutor(4) as pool:
        for j in range(0,len(train),16):
            for x,y,c in pool.map(lambda r:crops(r,a.repeats,a.seed),train[j:j+16]):
                pos=len(positions)
                raw[pos:pos+a.repeats]=np.concatenate((x,pack_rgb(y)),axis=-1)
                positions.extend(c)
            if (j//16)%10==0:print('Pairs',len(positions),n,round(time.monotonic()-start,1),flush=True)
    assert len(positions)==n
    raw.flush()
    del raw
    tmp.replace(dest)
    sha=digest(dest)
    if a.check:
        ref=OUT/a.check
        info=json.loads((ref/'cache.json').read_text(encoding='utf8'))
        assert info['finished'] and positions==info['positions']
        old=np.load(ref/'pack.npy',mmap_mode='r',allow_pickle=False)
        data=np.load(dest,mmap_mode='r',allow_pickle=False)
        for i in range(0,n,32):
            assert np.array_equal(data[i:i+32],old[i:i+32,:,:,:51])
        print('All pair coordinates and pixels match',a.check)
    atomic_json(folder/'cache.json',dict(config=cfg,positions=positions,elapsed=time.monotonic()-start,checks=[],
                                         finished=True,sha=sha))
    print('Training pairs',len(positions),sha)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--repeats',type=int,default=4)
    p.add_argument('--seed',type=int,default=2304)
    p.add_argument('--flickr',action='store_true')
    p.add_argument('--check')
    main(p.parse_args())
