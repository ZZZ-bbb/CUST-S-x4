"""Export audited supplementary results for the live four-block comparison."""
from pathlib import Path
from x4_four_eval import ROOT, PUB, update, read, tr, stamp, SHA
from x4_four_review import compare_csv


def refresh():
    payload=dict(updated=stamp(),teacher=SHA)
    if (ROOT/'ridge/valid.json').exists():
        s=read(ROOT/'ridge/screen.json')
        entry=read(ROOT/'ridge/valid.json')[0]
        assert entry['tag']==s['best'] and tr.digest(ROOT/'ridge'/(entry['tag']+'.pt'))==entry['sha']
        effect=compare_csv(ROOT/'ridge'/(s['best']+'.csv'),ROOT/'prune/cut_1278.csv','ridge','direct')
        payload['ridge']=dict(**entry,paired=effect)
        if (ROOT/'ridge/matched.json').exists():
            m=read(ROOT/'ridge/matched.json')
            assert m['after']['sha']==entry['sha']
            payload['ridge']['matched']=dict(before=m['before']['psnr'],**m['change'])
    if (ROOT/'flops.json').exists():
        costs=read(ROOT/'flops.json')
        payload['flops']={k:{'eight':v['eight']['flops']/1e9,'four':v['four']['flops']/1e9,'saved':v['saved']} for k,v in costs['shapes'].items()}
    if (ROOT/'pair01/paired_review.json').exists():
        payload['review']=read(ROOT/'pair01/paired_review.json')
    local=ROOT/'local01/probe_008000.json'
    if local.exists():
        l=read(local)
        assert l['complete'] and l['step']==8000 and l['n']==100
        payload['local_steps']=l['steps']
    stages=[]
    for path in sorted(ROOT.glob('*/status.json')):
        obj=read(path)
        if obj['stage'] not in ('tuned','long_complete'):continue
        info=read(path.parent/'config.json')
        rows=read(path.parent/'valid.json')
        if not rows:continue
        last=rows[-1]
        assert last['n']==100 and last['step']==info['steps']
        assert tr.digest(path.parent/(last['tag']+'.pt'))==last['sha']
        tag=path.parent.name
        stage=dict(name=tag,method=info.get('method'),steps=info['steps'],seed=info.get('seed'),init=info.get('init'),
                    run=last,matched=bool(info.get('replay')=='pair01' or info.get('same_crops')=='pair01'),
                    same_crops=info.get('same_crops') or info.get('replay'),
                    history=[{'step':v['step'],'psnr':v['psnr'],'ssim':v['ssim']} for v in rows])
        if stage['matched']:
            checkfile='replayed.json' if info.get('replay') else 'matched.json'
            assert read(path.parent/checkfile)['sampler_state_match']
            stage['paired']=compare_csv(path.parent/(last['tag']+'.csv'),ROOT/'pair01/plain_008000.csv',tag,'plain')
        stages.append(stage)
    payload['stages']=stages
    for name in ('latency','long_comparison','mechanism','spatial_prior','final_report','replications','recovery'):
        path=ROOT/(name+'.json')
        if path.exists():payload[name]=read(path)
    tr.atomic_json(PUB.with_name('four_analysis.json'),payload)
    print('Updated',payload['updated'],list(payload),flush=True)
    if 'ridge' in payload:print('Ridge:',payload['ridge']['paired'],flush=True)


if __name__=='__main__':refresh()
