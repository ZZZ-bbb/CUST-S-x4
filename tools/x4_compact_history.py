"""Publish paired validation history for the compact SR page."""
import json
from x4_compact import OUT, BASE
from train_x4 import atomic_json

def read(f):
    return json.loads(f.read_text(encoding='utf8'))

def update():
    rows=[]
    for d in sorted(OUT.iterdir()):
        if not d.is_dir() or not (d/'valid.json').is_file():continue
        c=read(d/'config.json')
        v=read(d/'valid.json')
        if not v:continue
        teacher=('SST-XL+' if 'cache' in c else 'Graphene-light') if c['mix'] else '无教师'
        if c.get('objective')=='gated':teacher+=' · 局部加权'
        if c.get('objective')=='psnr':teacher+=' · 对数误差'
        for r in v:
            rows.append(dict(name=c['name'],params=c['params'],teacher=teacher,mix=c['mix'],patch=c['patch'],data=c.get('dataset','DIV2K'),
                             frequency=c.get('fft',0.),window=c.get('offset',0),sizes=c.get('sizes'),ranks=c.get('ranks'),**r))
    rows.sort(key=lambda r:((OUT/r['name']/'config.json').stat().st_mtime_ns,r['step']))
    atomic_json(BASE/'dashboard/dist/samples/compact_history.json',dict(runs=rows))
    print(len(rows),'historical validation records')

if __name__=='__main__':update()
