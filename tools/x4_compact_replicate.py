"""Fixed-setting repetitions of the locked 296K x4 training procedure.

Usage: py -3.11 -B tools/x4_compact_replicate.py r2
Run r2, then r3. These jobs do not overwrite the selected model or select on test.
"""
import argparse
from argparse import Namespace
import json
from pathlib import Path
import subprocess
import sys
import torch
from x4_compact import BASE, OUT
from train_x4 import digest, atomic_json
from train_x4_compact import PUB, stamp


FOLDER=OUT/'replication'
LIVE=PUB.with_name('compact_repeat.json')
PROTOCOL_SHA='227d3810b7335c2fe05348f0af3e05eb57e0386f3bf94bd97e149e86199a1f91'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def plan():
    assert digest(FOLDER/'protocol.json')==PROTOCOL_SHA
    p=read(FOLDER/'protocol.json')
    assert p['published_sha256']==digest(OUT/'compact_x4.pt')
    assert p['selection_sha256']==digest(OUT/'selection.json')
    assert read(OUT/'selection.json')['selected']['params']==p['parameters']
    return p


def check_train(prefix,phase,seed,init,cache):
    ref=read(OUT/('yctrl01' if phase=='initial' else 'full01')/'config.json')
    folder=OUT/prefix/phase
    actual=read(folder/'config.json')
    for k in ('name','init','base','cache_sha','cache','seed'):
        ref.pop(k)
    for k,v in ref.items():assert actual[k]==v,(k,v,actual[k])
    assert actual['name']==prefix+'/'+phase and actual['seed']==seed
    assert actual['cache']==cache and actual['init']==init and actual['base']==digest(OUT/init)
    expected=actual['train_sha'] if cache=='full' else read(OUT/cache/'cache.json')['sha']
    assert expected==actual['cache_sha']
    s=read(folder/'status.json')
    assert s['stage']=='complete' and s['step']==s['steps']==actual['steps']
    assert s['valid'][-1]['step']==actual['steps']
    assert all(not v['kd'] for v in s['loss'])


def train(prefix,phase,seed):
    folder=OUT/prefix/phase
    initial=phase=='initial'
    init='context08.pt' if initial else prefix+'/initial/ema_002200.pt'
    cache='div96' if initial else 'full'
    status=folder/'status.json'
    if status.is_file() and read(status)['stage']=='complete':
        check_train(prefix,phase,seed,init,cache)
        print('Already complete',prefix,phase,flush=True)
        return
    args=[sys.executable,'-B','-u','tools/train_x4_compact.py',prefix+'/'+phase,'--cache',cache,'--init',init,
          '--from-deploy','--offset','8','--objective','psnr','--fft','0.0025','--patch','80','--border','8',
          '--batch','4' if initial else '6','--lr','5e-6' if initial else '8e-6',
          '--steps','2200' if initial else '5000','--eval',*(['400','1000'] if initial else ['750','2000','3500']),
          '--decay','0.995' if initial else '0.997','--yweight','0','--mix','0','--seed',str(seed),'--replicate']
    print('Training',args,flush=True)
    subprocess.run(args,cwd=BASE,check=True)
    check_train(prefix,phase,seed,init,cache)


def check_export(prefix,p):
    path=OUT/prefix/'deploy.pt'
    cp=torch.load(path,map_location='cpu',weights_only=True)
    assert cp['count']==p['parameters']==sum(v.numel() for v in cp['params'].values())
    assert cp['info']['source_sha256']==digest(OUT/prefix/'fit/refit.pt')
    assert cp['ranks']==[[24,24]]*8 and cp['sizes']==p['windows']
    assert cp['half_code_correction']==p['projection']
    for k in ('group','flank','offset','reuse','reduction'):assert cp[k]==p[k]
    for t in cp['params'].values():assert t.dtype==torch.float32 and torch.isfinite(t).all()
    return digest(path)


def run(tag):
    p=plan()
    rep=next(x for x in p['prespecified_repeats'] if x['id']==tag)
    prefix='replication/'+tag
    root=OUT/prefix
    root.mkdir(exist_ok=True,parents=True)
    def phase(name):
        atomic_json(LIVE,dict(stage='loading',step=0,steps=1,updated=stamp(),config=dict(name=prefix+'/'+name)))
    train(prefix,'initial',rep['initial_seed'])
    train(prefix,'full',rep['full_seed'])
    import x4_compact_spectrum as spec
    import x4_compact_gauge as gauge
    import x4_compact_refit as fit
    import x4_compact_freeze as export
    import x4_compact_benchmark as bench
    phase('spectrum')
    spectrum=prefix+'/spectrum'
    weight=prefix+'/full/ema_005000.pt'
    basis=prefix+'/basis.pt'
    f=prefix+'/fit'
    specfile=root/'spectrum/metadata.json'
    if not specfile.exists() or read(specfile).get('full_rank_max_abs_error',1)>=1e-8:
        spec.collect(Namespace(name=spectrum,weight=weight,device='cpu',cache=p['fit_cache'],n=p['calibration_tiles'],batch=2))
    meta=read(specfile)
    assert meta['sha']==digest(OUT/weight) and meta['stats_sha']==digest(root/'spectrum/statistics.pt')
    assert meta['positions']==read(OUT/'spec02/metadata.json')['positions']
    if not (OUT/basis).is_file():
        gauge.prepare(Namespace(output=basis,source=None,ranks=None,rank=p['rank'],offset=p['offset'],
                               calibration=spectrum,multiplier=1.))
    assert read(root/'basis.json')['sha']==digest(OUT/basis)
    assert torch.load(OUT/basis,map_location='cpu',weights_only=True)['info']['source_sha256']==meta['sha']
    if not (root/'fit/refit.pt').is_file():
        fit.PUB=LIVE
        fit.run(Namespace(name=f,cache=p['fit_cache'],calibration=spectrum,init=basis,device='cuda',
                          steps=p['per_layer_steps'],fit=384,check=32,seed=rep['layer_seed'],batch=20,lr=.0006,live=True))
    cfg=read(root/'fit/config.json')
    assert cfg['teacher_sha']==meta['sha'] and cfg['source']==digest(OUT/basis)
    assert cfg['seed']==rep['layer_seed'] and read(root/'fit/status.json')['stage']=='complete'
    assert len(set(v[1] for v in cfg['positions']))==416
    assert not {v[1] for v in cfg['positions']}.intersection(v[1] for v in meta['positions'])
    phase('export')
    if not (root/'deploy.pt').is_file():
        opts=read(OUT/'selection.json')['configuration']
        opts.update(source=f+'/refit.pt',output=prefix+'/deploy.pt')
        export.main(Namespace(**opts))
    sha=check_export(prefix,p)
    lock=dict(protocol=digest(FOLDER/'protocol.json'),model_sha=sha,fit_sha=digest(root/'fit/refit.pt'),
              steps=[2200,5000,1000],seed=rep,reference=p['published_sha256'])
    if (root/'lock.json').exists():assert lock==read(root/'lock.json')
    else:atomic_json(root/'lock.json',lock)
    print('Locked repeat',tag,sha,flush=True)
    torch.cuda.empty_cache()
    bench.PUB=LIVE
    for split in ['valid','test']:
        target=root/split/'verified.json'
        if not target.exists():
            bench.run(Namespace(name=prefix+'/'+split,model=root/'deploy.pt',valid=split=='valid',live=True))
        scores=read(target)
        assert scores['config']['model_sha']==sha and scores['audit']['score_file_sha']==digest(root/split/'per_image.csv')
        print(tag,split,scores['results'][-1]['delta'],flush=True)
    assert plan()==p


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('repeat',choices=['r2','r3'])
    run(cli.parse_args().repeat)
