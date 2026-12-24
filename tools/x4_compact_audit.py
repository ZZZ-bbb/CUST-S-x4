"""Independent artifact, data provenance, per-image, cost and deployment checks."""
import json
import zipfile
import hashlib
import numpy as np
import torch
from x4_compact import OUT,setup,count
from x4_compact_fast import load_deploy
from train_x4 import read_csv,digest,atomic_json,MAN


def read(f):
    return json.loads((OUT/f).read_text(encoding='utf8'))


def sensitivity(table):
    """Descriptive stability checks, never used in model or hyperparameter selection."""
    values=np.array([float(r['psnr'])-float(r['reference']) for r in table])
    sets=np.array([r['dataset'] for r in table])
    trim=int(len(values)*.05)
    idx=np.isin(sets,['Urban100','Manga109'])
    return dict(excluding={k:float(values[sets!=k].mean()) for k in np.unique(sets)},
                trim_per_tail=trim,trimmed_mean=float(np.sort(values)[trim:-trim].mean()),
                geometric_mse_change_pct=float(100*np.expm1(-np.log(10)*values.mean()/10)),
                urban_manga_fraction=float(values[idx].sum()/values.sum()),
                above_005=int(np.sum(values>.05)),below_neg_005=int(np.sum(values<-.05)))


def check_two_column(sha):
    from pathlib import Path
    root=Path(__file__).resolve().parent
    data=read('two_column/report.json')
    check=read('two_column/checks.json')
    assert data['sha']==sha and data['python_sha']==digest(root/'x4_compact_two_column.py')
    assert data['cuda_sha']==check['source_sha']==digest(root/'x4_pair_pv.cu')
    assert data['rounds']==9 and data['fp32'] and not data['tf32']
    assert len(check['cpu'])==42 and max(x['err'] for x in check['cpu'])<1e-10
    assert len(check['cuda'])==30
    assert [v['n'] for v in data['pv']]==[400,484,576,676]
    for v in data['pv']:
        n=v['n']
        assert v['channels']==24 and v['windows']==64
        assert v['dense_products']==n*n*24
        assert v['pair_products']==72*((n//2)**2+n)
        assert v['padded_products']==72*(((n+63)//64*32)**2+n)
        times=v['timings']
        assert abs(v['ratio']-times['pair']['ms']/times['dense']['ms'])<1e-9
    for group in [v['timings'] for v in data['pv']]+list(data['network'].values()):
        for row in group.values():
            assert len(row['observations'])==9 and np.median(row['observations'])==row['ms']
    valid={x['id']:x for x in read_csv(OUT/'locked_valid/per_image.csv')}
    assert len(data['validation'])==15
    for i in range(801,806):
        key=f'{i:04d}'
        case={v['mode']:v for v in data['validation'] if v['id']==key}
        assert set(case)=={'pair','fused','dense'}
        assert abs(float(valid[key]['psnr'])-case['fused']['psnr'])<1e-4
        for name,row in case.items():assert abs(row['delta']-(row['psnr']-case['fused']['psnr']))<1e-10
    return dict(max_abs=max(v['pair_max_abs'] for v in data['pv']),
                pv_ratio=[v['ratio'] for v in data['pv']],
                network_ratio={k:x['pair']['ms']/x['fused']['ms'] for k,x in data['network'].items()})


def matched_control(model_sha,official_sha):
    cfg=read('matched_control/control.json')
    assert cfg['params']==296013 and cfg['official_params']==309213
    assert cfg['model_sha']==model_sha and cfg['official_sha']==official_sha
    assert cfg['sizes']==[12,14,16,18]*2 and cfg['group']==10 and cfg['flank']==32 and not cfg['projection']
    assert len(cfg['fp64'])==4 and max(v['max_abs'] for v in cfg['fp64'])<1e-8
    perf=read('matched_control/speed.json')
    assert perf['plan']==cfg and len(perf['network'])==3
    result=dict(params=cfg['params'],fingerprint=cfg['control_sha'],speed={})
    for shape,stats in perf['network'].items():
        for name in ['control','deploy']:
            values=stats[name]['observations']
            assert len(values)==perf['rounds'] and float(np.median(values))==stats[name]['ms']
        result['speed'][shape]=stats['deploy']['ms']/stats['control']['ms']
    for mode,n in [('valid',100),('test',328)]:
        q=read(f'matched_control/{mode}_comparison.json')
        tab=OUT/f'matched_control/{mode}_images.csv'
        official=OUT/f'locked_{mode}/per_image.csv'
        assert q['config']==cfg and q['split']==mode
        assert q['source_sha']==digest(official) and q['csv_sha']==digest(tab)
        compare={(r['dataset'],r['id']):r for r in read_csv(official)}
        rows=read_csv(tab)
        assert len(rows)==len(compare)==len({(r['dataset'],r['id']) for r in rows})==n
        for r in rows:
            ref=compare[r['dataset'],r['id']]
            for k,orig in [('psnr','psnr'),('ssim','ssim'),('official','reference'),('official_ssim','ssim_reference')]:
                assert float(r[k])==float(ref[orig])
        for stats in q['results']:
            g=[r for r in rows if stats['dataset']==r['dataset']] if stats['n']!=n else rows
            diffs=np.array([float(r['psnr'])-float(r['reference']) for r in g])
            assert len(g)==stats['n'] and abs(diffs.mean()-stats['delta'])<1e-10
            assert abs(np.mean([float(r['ssim'])-float(r['ssim_reference']) for r in g])-stats['ds'])<1e-10
            assert sum(diffs>0)==stats['wins'] and sum(diffs<0)==stats['losses']
        drift=np.mean([float(r['reference'])-float(r['official']) for r in rows])
        assert abs(q['control_vs_official']['delta']-drift)<1e-10
        result[mode]=dict(delta=stats['delta'],ssim_delta=stats['ds'],control_drift=drift)
    return result


def audit_lineage():
    train,valid=[read_csv(MAN/s) for s in ('train_x4.csv','valid_x4.csv')]
    recorded={r['id'] for r in train}
    assert len(recorded)==800 and len(valid)==100
    assert recorded.isdisjoint(r['id'] for r in valid)
    src=read('selection.json')
    selected=src['configuration']['source']
    assert digest(OUT/selected)==src['training_sha']
    assert src['input_config_sha']==digest(OUT/src['validation_run']/'config.json')
    assert src['validation_sha']==digest(OUT/src['validation_run']/'scores.csv')
    assert selected in ('refit24/refit.pt','balance01/ema_004000.pt')
    configs=['yctrl01','full01']
    if selected.startswith('balance01'):configs.append('balance01')
    for name in configs:
        cfg=read(name+'/config.json')
        assert not cfg['mix'] and cfg['teacher_sha'] is None
        assert cfg['base']==digest(OUT/cfg['init']) and cfg['train_sha']==digest(MAN/'train_x4.csv')
        assert cfg['valid_sha']==digest(MAN/'valid_x4.csv') and cfg['dataset']=='DIV2K'
    assert read('full01/config.json')['init']=='yctrl01/ema_002200.pt'
    assert read('yctrl01/config.json')['init']=='context08.pt'
    if 'balance01' in configs:assert read('balance01/config.json')['init']=='refit24/refit.pt'
    spec=read('spec02/metadata.json')
    gauge=read('basis24_init.json')
    fit=read('refit24/config.json')
    assert spec['sha']==digest(OUT/'full01/ema_005000.pt')==fit['teacher_sha']
    assert spec['stats_sha']==digest(OUT/'spec02/statistics.pt')
    assert gauge['sha']==fit['source']==digest(OUT/'basis24_init.pt')
    assert gauge['after']==298317 and gauge['before']==307533
    c,s=spec['positions'],fit['positions']
    assert all(r[0]=='DIV2K' and r[1] in recorded for r in c+s)
    assert len(c)==192 and len(s)==416 and fit['fit']==384 and fit['check']==32
    assert not set(r[1] for r in c)&set(r[1] for r in s)
    assert len({r[1] for r in s})==416
    return dict(train=800,valid=100,calibration_patches=len(c),calibration_images=len(set(r[1] for r in c)),fit_images=384,
                fit_check_images=32,selection=selected,training=configs,fit_source=spec['args']['weight'],
                max_qk_error=max(r['qk_error'] for r in gauge['layers']),max_value_error=max(r['v_error'] for r in gauge['layers']),
                fit_error_ratio=float(np.mean([float(r['ratio']) for r in read_csv(OUT/'refit24/fit.csv')])))


def run():
    setup()
    model=OUT/'compact_x4.pt'
    sha=digest(model)
    cp=torch.load(model,map_location='cpu',weights_only=True)
    m=load_deploy(model)
    assert count(m)==sum(z.numel() for z in cp['params'].values())==296013<300000
    assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in m.parameters())
    assert not list(m.buffers())
    plan=read('selection.json')
    assert plan['sha256']==sha
    audit=dict(model_sha=sha,model_count=count(m),state_buffers=0,lineage=audit_lineage())
    bundle=OUT/'CUST-296K-x4.zip'
    qa=read('CUST-296K-x4_audit.json')
    assert digest(bundle)==qa['zip_sha'] and qa['files']['compact_x4.pt']==sha and not any(qa['byte_max_errors'])
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None
        for name,key in qa['files'].items():
            assert hashlib.sha256(z.read('CUST-296K-x4/'+name)).hexdigest()==key
    audit['package_sha']=qa['zip_sha']
    for mode,n in [('valid',100),('test',328)]:
        d=OUT/('locked_'+mode)
        r=read('locked_'+mode+'/verified.json')
        cfg=r['config']
        assert cfg['model_sha']==sha and cfg['selection_sha']==digest(OUT/'selection.json')
        assert cfg['parameters']==cfg['stored_scalars']==296013 and cfg['reference_parameters']==309213
        assert cfg['split']==mode and cfg['vote']=='none' and cfg['tf32'] is False and cfg['dtype']=='fp32'
        assert cfg['manifest']==digest(MAN/('valid_x4.csv' if mode=='valid' else 'test.csv'))
        table=read_csv(d/'per_image.csv')
        assert digest(d/'per_image.csv')==r['audit']['score_file_sha']
        assert len(table)==n==len({(x['dataset'],x['id']) for x in table})
        for q in r['results']:
            rows=[x for x in table if x['dataset']==q['dataset']] if q['n']!=n else table
            dp=np.array([float(t['psnr'])-float(t['reference']) for t in rows])
            ds=np.array([float(t['ssim'])-float(t['ssim_reference']) for t in rows])
            assert len(rows)==q['n'] and abs(dp.mean()-q['delta'])<1e-10 and abs(ds.mean()-q['ds'])<1e-10
            assert q['wins']==sum(dp>0) and q['ties']==sum(dp==0) and q['losses']==sum(dp<0)
            assert q['lo']<=q['delta']<=q['hi'] and q['ssim_lo']<=q['ds']<=q['ssim_hi']
        if mode=='valid':
            by_id={v['id']:v for v in read_csv(OUT/plan['validation_run']/'scores.csv')}
            key=plan['selected']['tag']
            replay=max(abs(float(x['psnr'])-float(by_id[x['id']][key+'_p'])) for x in table)
            assert replay<1e-4,replay
            audit['max_validation_psnr_drift']=replay
        else:
            test_cfg,test_table=cfg,table
            assert r['audit']['reference_replay_psnr']<1e-6
            assert r['audit']['reference_replay_ssim']<1e-7
            audit['macro']={k:float(np.mean([z[k] for z in r['results'][:-1]])) for k in ('psnr','ssim','reference','ssim_reference','delta','ds')}
            audit['image_mean']=r['results'][-1]
        audit[mode]=r['audit']
    speed,flops=read('locked_speed.json'),read('flops.json')
    assert speed['sha']==flops['sha']==sha and len(speed['network'])==7
    costs={}
    for shape,stats in speed['network'].items():
        sub=flops['data'][shape]
        delta=(sub['compact']['flops']-sub['EMA']['flops'])/1e9
        if shape in plan['selected']:
            assert abs(delta-plan['selected'][shape])<1e-5,(shape,delta,plan['selected'][shape])
        for name in ('deploy','EMA'):
            assert len(stats[name]['observations'])==speed['rounds']
            assert float(np.median(stats[name]['observations']))==stats[name]['ms']
        costs[shape]=dict(extra_gflop=delta,time_ratio=stats['deploy']['ms']/stats['EMA']['ms'],
                          memory_ratio=stats['deploy']['extra_mib']/stats['EMA']['extra_mib'])
    audit['costs']=costs
    if (OUT/'locked_cpu.json').exists():
        cpu=read('locked_cpu.json')
        assert cpu['sha']==sha and cpu['parameters']['deploy']==296013
        for network in cpu['network'].values():
            for stats in network.values():
                assert len(stats['observations'])==cpu['rounds']
                assert float(np.median(stats['observations']))==stats['ms']
        audit['cpu']=cpu['network']
    replay=read('package_replay.json')
    assert replay['zip_sha']==audit['package_sha'] and replay['model_sha']==sha
    assert len(replay['cases'])==5 and {v['dataset'] for v in replay['cases']}==set(test_cfg['sets'])
    for case in replay['cases']:
        first=next(x for x in test_table if x['dataset']==case['dataset'])
        assert case['id']==first['id']
        for metric,tol in [('psnr',1e-4),('ssim',1e-5)]:
            assert abs(float(first[metric])-case[metric])==case[metric+'_abs']<tol
    audit['cli_max_error']={m:max(c[m+'_abs'] for c in replay['cases']) for m in ('psnr','ssim')}
    control=read('runtime_control.json')
    assert control['sha']==sha and control['reference_sha']==test_cfg['reference_sha']
    assert control['params']==dict(EMA=309213,EMA_stream=309213,deploy_regular=296013,deploy=296013)
    assert len(control['fp64'])==4 and max(s['max_abs'] for s in control['fp64'])<1e-8
    assert set(control['network'])=={'180x320','270x480','360x640'}
    for shape,network in control['network'].items():
        for name in control['params']:
            stats=network[name]
            assert len(stats['observations'])==control['rounds']
            assert float(np.median(stats['observations']))==stats['ms']
        ratio=network['deploy']['ms']/network['EMA_stream']['ms']
        assert abs(100*(1-ratio)-control['latency_reduction_pct'][shape]['both_stream_gain_pct'])<1e-10
    audit['matched_runtime']=control['latency_reduction_pct']
    audit['equal_budget']=matched_control(sha,test_cfg['reference_sha'])
    audit['sensitivity']=dict(official=sensitivity(test_table),
                              equal=sensitivity(read_csv(OUT/'matched_control/test_images.csv')))
    audit['files']={f:digest(OUT/f) for f in ('selection.json','locked_speed.json','locked_cpu.json','flops.json','runtime_control.json',
                     'matched_control/valid_comparison.json','matched_control/test_comparison.json','matched_control/speed.json',
                     'package_replay.json','locked_valid/verified.json','locked_test/verified.json')}
    if (OUT/'two_column/report.json').is_file():
        audit['two_column']=check_two_column(sha)
        audit['files']['two_column/report.json']=digest(OUT/'two_column/report.json')
    if (OUT/'replication/report.json').is_file():
        replay=read('replication/report.json')
        assert replay['published']==sha==replay['runs'][0]['sha']
        assert replay['protocol']==digest(OUT/'replication/protocol.json')
        assert [r['id'] for r in replay['runs']]==['r1','r2','r3']
        values=[r['equal'] for r in replay['runs']]
        assert np.mean(values)==replay['mean'] and np.std(values,ddof=1)==replay['sd']
        for record in replay['runs'][1:]:
            folder=OUT/'replication'/record['id']
            assert digest(folder/'deploy.pt')==record['sha']
            for mode in ('valid','test'):
                v=read(f"replication/{record['id']}/{mode}/verified.json")
                assert v['config']['model_sha']==record['sha']
                assert digest(folder/mode/'per_image.csv')==v['audit']['score_file_sha']
                assert v['results'][-1]['delta']==record['valid' if mode=='valid' else 'delta']
        audit['replication']=dict(equal_mean=replay['mean'],equal_sd=replay['sd'])
        audit['files']['replication/report.json']=digest(OUT/'replication/report.json')
    atomic_json(OUT/'release_audit.json',audit)
    print('Artifact checks OK',sha,count(m),'max drift',audit['max_validation_psnr_drift'])
    print('Macro',audit['macro'])


if __name__=='__main__':run()
