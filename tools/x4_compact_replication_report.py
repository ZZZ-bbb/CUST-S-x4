"""Audit every predeclared CUST-296K repetition. Report all seeds without reselection."""
import argparse
import numpy as np
from train_x4 import atomic_json,digest,read_csv,write_rows
from train_x4_compact import stamp
from x4_compact_replicate import FOLDER,LIVE,OUT,PROTOCOL_SHA,plan,read,check_train,check_export
from x4_compact_benchmark import paired


def verify_inputs(root,tag,p):
    if tag=='r1':
        seeds=[read(OUT/d/'config.json')['seed'] for d in ('yctrl01','full01','refit24')]
        return p['published_sha256'],seeds
    item=next(x for x in p['prespecified_repeats'] if x['id']==tag)
    prefix='replication/'+tag
    seed=[item[k] for k in ('initial_seed','full_seed','layer_seed')]
    check_train(prefix,'initial',seed[0],'context08.pt',p['initial_cache'])
    check_train(prefix,'full',seed[1],prefix+'/initial/ema_002200.pt','full')
    c=read(root/'fit/config.json')
    assert c['seed']==seed[2] and c['steps']==p['per_layer_steps'] and (c['fit'],c['check'])==(384,32)
    meta=read(root/'spectrum/metadata.json')
    assert meta['positions']==read(OUT/'spec02/metadata.json')['positions']
    assert len(meta['positions'])==p['calibration_tiles'] and meta['stats_sha']==digest(root/'spectrum/statistics.pt')
    assert not {v[1] for v in meta['positions']}.intersection(v[1] for v in c['positions'])
    assert len({r[1] for r in c['positions']})==416
    assert c['teacher_sha']==meta['sha']==digest(root/'full/ema_005000.pt')
    assert c['source']==digest(root/'basis.pt')==read(root/'basis.json')['sha']
    assert c['cache_sha']==meta['cache_sha']==read(OUT/'div96/cache.json')['sha']
    sha=check_export(prefix,p)
    link=read(root/'lock.json')
    assert link['model_sha']==sha and link['seed']==item and link['fit_sha']==digest(root/'fit/refit.pt')
    assert link['protocol']==PROTOCOL_SHA and link['reference']==p['published_sha256']
    return sha,seed


def compare(folder,sha,split):
    ori=read(OUT/('locked_'+split)/'verified.json')
    result=read(folder/'verified.json')
    cfg=result['config']
    assert cfg['model_sha']==sha
    for k in ('parameters','stored_scalars','state_buffers','reference_sha','ref_key','vote','dtype','tf32','device',
              'torch','split','sets','manifest','metric','group','flank','offset','backend','sizes','ranks','reuse',
              'format','reduction','half_code_correction'):
        assert cfg[k]==ori['config'][k],(k,cfg[k],ori['config'][k])
    assert result['audit']['score_file_sha']==digest(folder/'per_image.csv')
    exact=OUT/'matched_control'
    baseline=read(exact/(split+'_comparison.json'))
    assert baseline['source_sha']==ori['audit']['score_file_sha']
    assert baseline['csv_sha']==digest(exact/(split+'_images.csv'))
    lookup={(r['dataset'],r['id']):r for r in read_csv(exact/(split+'_images.csv'))}
    ours=read_csv(folder/'per_image.csv')
    assert len(ours)==len(lookup)==(100 if split=='valid' else 328)
    assert {(r['dataset'],r['id']) for r in ours}==set(lookup)
    data=[]
    for r in ours:
        x=lookup[r['dataset'],r['id']]
        assert abs(float(r['reference'])-float(x['official']))<1e-6
        assert abs(float(r['ssim_reference'])-float(x['official_ssim']))<1e-7
        data.append(dict(dataset=r['dataset'],id=r['id'],psnr=float(r['psnr']),ssim=float(r['ssim']),
                         reference=float(x['reference']),ssim_reference=float(x['ssim_reference'])))
    table=[]
    for group in result['results']:
        part=data if group['n']==len(ours) else [v for v in data if v['dataset']==group['dataset']]
        assert len(part)==group['n']
        q=paired(part,group['dataset'])
        assert abs(q['psnr']-group['psnr'])<1e-10 and abs(q['ssim']-group['ssim'])<1e-10
        table.append(dict(dataset=group['dataset'],n=group['n'],psnr=q['psnr'],ssim=q['ssim'],
            delta=group['delta'],delta_ssim=group['ds'],equal=q['delta'],equal_ssim=q['ds'],
            lo=q['lo'],hi=q['hi'],wins=q['wins'],losses=q['losses']))
    return table


def summary(publish):
    p=plan()
    runs=[]
    results=[]
    for tag in ['r1']+[d['id'] for d in p['prespecified_repeats']]:
        root=OUT if tag=='r1' else FOLDER/tag
        prefix='locked_' if tag=='r1' else ''
        if not (root/(prefix+'test')/'verified.json').is_file():
            assert not publish,'Run both repetitions before publishing.'
            continue
        sha,seeds=verify_inputs(root,tag,p)
        valid=compare(root/(prefix+'valid'),sha,'valid')
        test=compare(root/(prefix+'test'),sha,'test')
        if tag=='r1':
            assert abs(test[-1]['equal']-read(OUT/'matched_control/test_comparison.json')['results'][-1]['delta'])<1e-9
        results.extend([dict(id=tag,**entry) for entry in valid+test])
        row=dict(id=tag,label={'r1':'发布权重','r2':'复训 1','r3':'复训 2'}[tag],sha=sha,seeds=seeds,
                 valid=valid[-1]['delta'],valid_equal=valid[-1]['equal'],**test[-1])
        print(tag,seeds,'valid',row['valid'],'test',row['psnr'],'vs matched',row['equal'],flush=True)
        runs.append(row)
    if publish:
        assert len({r['sha'] for r in runs})==len(runs)==3
        by_set=[]
        for name in dict.fromkeys(x['dataset'] for x in results):
            subset=[x for x in results if x['dataset']==name]
            assert len(subset)==3
            agg=dict(dataset=name)
            for key in ('psnr','ssim','delta','delta_ssim','equal','equal_ssim'):
                xs=[x[key] for x in subset]
                agg[key+'_mean']=float(np.mean(xs))
                agg[key+'_sd']=float(np.std(xs,ddof=1))
                agg[key+'_min']=float(min(xs))
                agg[key+'_max']=float(max(xs))
            by_set.append(agg)
        data=dict(stage='reported',published=p['published_sha256'],protocol=PROTOCOL_SHA,
                  runs=runs,mean=by_set[-1]['equal_mean'],sd=by_set[-1]['equal_sd'],by_set=by_set)
        write_rows(FOLDER/'per_set.csv',results)
        write_rows(FOLDER/'spread.csv',by_set)
        atomic_json(FOLDER/'report.json',data)
        atomic_json(LIVE,dict(**data,updated=stamp()))
        print('Three training runs',data['mean'],data['sd'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    summary(parser.parse_args().publish)
