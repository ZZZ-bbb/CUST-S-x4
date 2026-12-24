"""Validate and compare the checkpoints from additional four-stage runs."""
import argparse
import torch
from x4_four_report import timeline
from x4_four_review import compare_csv
from x4_four_benchmark import record
from x4_four_eval import ROOT,read,tr
from x4_four import load_four


def validate(folder):
    cfg=read(folder/'config.json')
    status=read(folder/'status.json')
    assert status['stage'] in ('tuned','long_complete') and status['step']==cfg['steps']
    state=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
    assert state['config']==cfg and state['step']==cfg['steps']
    assert read(folder/'audit.json')['teacher_unchanged']
    assert state['valid']==read(folder/'valid.json')
    final=state['valid'][-1]
    path=folder/(final['tag']+'.pt')
    check=record(str(path.relative_to(ROOT)))
    state2=load_four(path).state_dict()
    assert set(state2)==set(state['ema']) and all(torch.equal(state2[k],v) for k,v in state['ema'].items())
    trace=timeline(path)
    out=dict(name=folder.name,step=cfg['steps'],method=cfg['method'],psnr=check['validation'],
             ssim=final['ssim'],sha=check['sha'],init=cfg['init'],source_sha=cfg['init_sha'],
             total=sum(i['steps'] for i in trace),time=status['elapsed'])
    print(folder.name,'steps, total, val, delta',cfg['steps'],out['total'],out['psnr'],final['delta'],flush=True)
    return out


def comparison(name,baseline):
    folder,other=ROOT/name,ROOT/baseline
    current=validate(folder)
    cfg=read(folder/'config.json')
    ctrl=read(other/'config.json')
    same_data=cfg.get('same_crops')==baseline or cfg.get('replay')==baseline
    assert same_data
    for k in ('train_sha','valid_sha','seed','steps','lr','decay','warmup','patch','batch'):
        assert cfg[k]==ctrl[k]
    assert cfg.get('bank_seed')==ctrl.get('bank_seed')
    sample=read(folder/('matched.json' if cfg.get('same_crops') else 'replayed.json'))
    assert sample['sampler_state_match']
    actual=read(folder/'audit.json')['markers']
    ref=read(other/'audit.json')['markers']
    for i in ref:
        j=next(s for s in actual if s['step']==i['step'])
        assert j['lr']==i['lr'] and j['hr']==i['hr']
    if 'arms' not in ctrl:validate(other)
    results=[]
    for item in read(folder/'valid.json'):
        k=item['step']
        opt=[rec for rec in read(other/'valid.json') if rec['step']==k and ('arms' not in ctrl or rec['arm']=='plain')]
        if not opt:continue
        base=opt[0]
        effect=compare_csv(folder/(item['tag']+'.csv'),other/(base['tag']+'.csv'),name,baseline)
        assert abs(effect['delta']-(item['psnr']-base['psnr']))<1.e-8
        results.append(dict(step=k,psnr=item['psnr'],control=base['psnr'],**effect))
    assert results and results[-1]['step']==current['step']
    match=cfg['init_sha']==ctrl['init_sha']
    info=dict(**current,baseline=baseline,same_init=match,same_data=True,deltas=results)
    tr.atomic_json(folder/'comparison.json',info)
    final=results[-1]
    position='同一起点' if match else '不同初始化'
    change=final['delta']
    control_label=baseline+' 的普通组' if 'arms' in ctrl else baseline
    summary=(f"重放同一批输入，{position}。{name} 与 {control_label} 均更新 {current['step']:,} 步。"
             f"前者减后者为 {change:+.5f} dB，95% 逐图区间 [{final['lo']:+.5f}, {final['hi']:+.5f}] dB。")
    previous=ROOT/'long_comparison.json'
    report=read(previous)['pairs'] if previous.is_file() else {}
    report[name]=info
    tr.atomic_json(previous,dict(summary=summary,pairs=report))
    print('matched',baseline,change,final['lo'],final['hi'],final['wins'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('control',nargs='?')
    a=p.parse_args()
    if a.control:comparison(a.name,a.control)
    else:validate(ROOT/a.name)
