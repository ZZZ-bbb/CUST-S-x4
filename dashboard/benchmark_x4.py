"""Compile verified x4 scores and paper rows for the SR dashboard."""
import argparse,csv,json,datetime,hashlib,math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE.parent/'runs'/'x4'/'benchmark_x4'
PUB=HERE/'dist'/'samples'
SETS=dict(Set5=5,Set14=14,BSD100=100,Urban100=100,Manga109=109)
AUX_WEIGHT={'S':.0005,'T':.005,'T2':.01,'T3':.02}
ARMS=tuple(AUX_WEIGHT)
CUST='https://github.com/jwgdmkj/CUST'
GRAPH='https://github.com/skethz/Graphene'
SST='https://arxiv.org/html/2603.06738v2'
PAPERS=[
 ('p_cust','CUST-Small',309000,'DIV2K','同规模 · 表 2','公开报告值，未假定权重键与本机 EMA 相同。','https://arxiv.org/html/2607.11088v1',
  [32.46,.8982,28.85,.7862,27.73,.7411,26.60,.7995,31.14,.9145]),
 ('p_echo','EchoSR-lite',257000,'DF2K','同量级 · 表 VI','与本机采用不同的训练集。','https://arxiv.org/html/2605.17470v2#S4.T6',
  [32.29,.8961,28.69,.7835,27.64,.7381,26.18,.7874,30.80,.9104]),
 ('p_iet','IET-light',801000,'DIV2K','轻量 · 表 8','先训练 ×2，再微调至 ×4。','https://arxiv.org/html/2601.08341v2',
  [32.70,.9019,29.00,.7908,27.85,.7464,27.41,.8227,31.73,.9226]),
 ('p_graph','Graphene-light',691600,'DF2K','轻量 · 表 14','预印本报告，另列公开权重实测。','https://arxiv.org/html/2611.11139v2',
  [32.80,.9007,29.19,.7922,27.94,.7468,27.79,.8243,31.93,.9225]),
 ('p_sstl','SST-L',21300000,'DFLIP','大型 · 表 3','论文报告的多数据集训练结果。',SST,
  [33.25,.9080,29.58,.8016,28.07,.7541,28.90,.8549,33.00,.9334]),
 ('p_sst','SST-XL+',34900000,'DFLIP','大型 · 表 9','预印本扩展模型，训练块为 96 × 96。',SST,
  [33.24,.9078,29.66,.8025,28.12,.7555,29.38,.8636,33.40,.9360])]
LOCAL=[
 ('J','J · MEDA-JEPA','DIV2K','本项目 · 500 步','从 CUST-Small EMA 在 DIV2K 微调，测试只运行学生。',''),
 ('EMA','CUST-Small EMA','DIV2K','S 和 J 的起点','作者公开 params_ema 权重。',CUST),
 ('CUST','CUST-Small','DIV2K','普通权重','同一文件的 params 权重。',CUST),
 ('Graphene','Graphene-light','DF2K','轻量前沿 · EMA','官方 ×4 参考权重，单次整图推理，按作者设置翻转补边。',GRAPH),
 ('RLFN','RLFN-cut','DF2K','轻量参照','NTIRE 2022 的四块剪枝版，使用 team04_rlfn.pth。','https://arxiv.org/pdf/2205.07514#page=8'),
 ('IMDN','IMDN','DIV2K','经典参照','作者发布的 IMDN_x4。','https://github.com/Zheng222/IMDN'),
 ('PLKSR-tiny','PLKSR-tiny','DIV2K','卷积参照','作者发布的 DIV2K ×4 权重。','https://github.com/dslisleedh/PLKSR'),
 ('Bicubic','Bicubic','无需训练','插值参照','同一套测试配对文件的双三次插值复核。','')]


def load(f):
    return json.loads((RUN/f).read_text(encoding='utf8'))


def table(f):
    with (RUN/f).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def sha(f):return hashlib.sha256((RUN/f).read_bytes()).hexdigest()


def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False,ensure_ascii=False),encoding='utf8')
    tmp.replace(path)


def csvfile(path,rows):
    temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def paired(rows,arm='J',comps=('EMA','CUST','Graphene','RLFN','IMDN','PLKSR-tiny','Bicubic')):
    rng=np.random.default_rng(2304)
    subsets={k:[r for r in rows if r['dataset']==k] for k in SETS}
    idx={k:rng.integers(0,n,size=(20000,n)) for k,n in SETS.items()}
    result=[]
    def record(k,d,means,model,metric):
        lo,hi=np.quantile(means,[.025,.975])
        result.append(dict(dataset=k,delta=arm+'-'+model,metric=metric,n=len(d),mean=float(d.mean()),
                           lo=float(lo),hi=float(hi),median=float(np.median(d)),wins=int((d>0).sum()),
                           ties=int((d==0).sum()),losses=int((d<0).sum())))
    for model in comps:
        for metric in ('psnr','ssim'):
            total=np.zeros(20000)
            full=[]
            for k,v in subsets.items():
                d=np.array([r[arm+'_'+metric]-r[model+'_'+metric] for r in v])
                boot=d[idx[k]].sum(1)
                record(k,d,boot/len(v),model,metric)
                total+=boot
                full.extend(d)
            record('all_328',np.array(full),total/len(full),model,metric)
    return result


def add_student_results(rows,models,pairs,arm):
    assert arm in ARMS
    run=RUN.parent/('jepa_'+arm.lower())
    folder=run/'analysis'
    if not (folder/'test.json').is_file():return
    test=load(folder/'test.json')
    audit=test['audit']
    cfg=load('config.json')
    assert audit['passed'] and test['step']==500 and test['params']==309213
    assert test['counts']==SETS and test['n']==len(rows)==328
    assert all(test[k]==cfg[k] for k in ('scale','split','precision','ensemble','metric'))
    assert all(sha(f)==audit['reference_sha256'][f] for f in ('per_image.csv','config.json','audit.json'))
    assert sha(run/'config.json')==audit['training_config_sha']
    assert sha(run/f'{arm}_000500.pt')==test['hashes'][arm] and test['keys'][arm]=='params'
    assert all(test['hashes'][m]==cfg['hashes'][m] for m in ('J','EMA'))
    earlier=ARMS[:ARMS.index(arm)]
    controls=(*reversed(earlier),'J','EMA')
    if arm=='S':
        prior=load(folder/'audit.json')
        assert prior['passed'] and prior['student_params']==test['params']
        assert prior['base_sha256']==test['hashes']['EMA']
        assert all(prior['export_sha256'][m]==test['hashes'][m] for m in ('S','J'))
        name='S · SST-XL+ 教师'
        note='训练时以冻结的 SST-XL+ 生成目标特征。评测只使用第 500 步的 CUST-Small 学生。'
    else:
        for k in earlier:
            assert any(m['id']==k for m in models), f'{arm} requires the verified {k} benchmark'
            prior=RUN.parent/('jepa_'+k.lower())
            assert sha(prior/'analysis'/'test.json')==audit[k.lower()+'_test_sha']
            assert sha(prior/'analysis'/'test_per_image.csv')==audit[k.lower()+'_per_image_sha']
            assert sha(prior/f'{k}_000500.pt')==test['hashes'][k] and test['keys'][k]=='params'
        scfg=load(RUN.parent/'jepa_s'/'config.json')
        weight=AUX_WEIGHT[arm]
        assert scfg['aux_weight']==AUX_WEIGHT['S'] and load(run/'config.json')==dict(scfg,aux_weight=weight)
        if (folder/'audit.json').is_file():
            train=load(folder/'audit.json')
            assert train['passed'] and train['export_sha256'][arm]==test['hashes'][arm]
        name=f"{arm} · 辅助损失权重 ×{weight/AUX_WEIGHT['S']:.0f}"
        note=f'沿用 S 的冻结教师、训练裁块与遮挡位置，将辅助损失权重从 0.0005 提高到 {weight:g}。评测只运行第 500 步学生。'
    for key in ('per_image','summary','paired'):
        assert sha(folder/('test_'+key+'.csv'))==audit[key+'_sha']
    other=table(folder/'test_per_image.csv')
    by_id={(r['dataset'],r['id']):r for r in other}
    assert len(by_id)==len(other)==len(rows)
    for r in rows:
        s=by_id[r['dataset'],r['id']]
        for metric in ('psnr','ssim'):
            for model in controls:
                key=model+'_'+metric
                assert float(s[key])==r[key]
            r[arm+'_'+metric]=float(s[arm+'_'+metric])
    values={d:{m:float(np.mean([r[arm+'_'+m] for r in rows if r['dataset']==d]))
               for m in ('psnr','ssim')} for d in SETS}
    summary={(r['dataset'],r['model']):r for r in test['summary']}
    assert len(summary)==len(test['summary'])==(1+len(SETS))*(1+len(controls))
    for d,n in dict(SETS,all_328=328).items():
        selected=rows if d=='all_328' else [r for r in rows if r['dataset']==d]
        for model in (arm,*controls):
            record=summary[d,model]
            assert record['n']==n==len(selected)
            assert all(abs(np.mean([r[model+'_'+m] for r in selected])-record[m])<1e-10 for m in ('psnr','ssim'))
    assert paired(rows,arm,controls)==test['paired'], f'{arm} bootstrap mismatch'
    models.insert(0,dict(id=arm,name=name,params=test['params'],group='本项目 · 500 步',
        train='DIV2K（教师 DFLIP）',note=note,
        url='',kind='local',scores=values))
    pairs.extend(test['paired'])


def add_compact(rows,models,cfg,pairs):
    folder=RUN.parent/'compact'/'locked_test'
    summary=folder/'verified.json'
    if not summary.is_file():return
    result=json.loads(summary.read_text(encoding='utf8'))
    c=result['config']
    assert c['split']=='test' and c['sets']==SETS and c['reference_sha']==cfg['hashes']['EMA']
    assert c['parameters']==c['stored_scalars']<300000 and c['state_buffers']==0
    assert c['manifest']==cfg['split']['test_sha']
    assert hashlib.sha256((folder.parent/c['checkpoint']).read_bytes()).hexdigest()==c['model_sha']
    assert hashlib.sha256((folder/'per_image.csv').read_bytes()).hexdigest()==result['audit']['score_file_sha']
    with (folder/'per_image.csv').open(encoding='utf-8-sig',newline='') as f:
        raw={(v['dataset'],v['id']):v for v in csv.DictReader(f)}
    assert len(raw)==len(rows)==328
    for r in rows:
        other=raw[r['dataset'],r['id']]
        assert abs(float(other['reference'])-r['EMA_psnr'])<1e-6
        assert abs(float(other['ssim_reference'])-r['EMA_ssim'])<1e-7
        for key in ('psnr','ssim'):r['C296_'+key]=float(other[key])
    values={d:{key:float(np.mean([r['C296_'+key] for r in rows if r['dataset']==d]))
               for key in ('psnr','ssim')} for d in SETS}
    for row in result['results'][:-1]:
        assert all(abs(row[k]-values[row['dataset']][k])<1e-10 for k in ('psnr','ssim'))
    # Keep the paired intervals identical to those in the independently locked report.
    group_stats=paired(rows,'C296',('EMA','J','Graphene'))
    summary={v['dataset']:v for v in result['results']}
    for record in group_stats:
        if record['delta']!='C296-EMA':continue
        sample=summary['总体' if record['dataset']=='all_328' else record['dataset']]
        key='delta' if record['metric']=='psnr' else 'ds'
        prefix='' if key=='delta' else 'ssim_'
        assert abs(record['mean']-sample[key])<1e-9
        record.update(lo=sample[prefix+'lo'],hi=sample[prefix+'hi'])
    pairs.extend(group_stats)
    teacher=c['info'].get('source','').startswith(('sst','yfit'))
    models.insert(0,dict(id='C296',name='CUST-296K',params=c['parameters'],kind='local',
        group='本项目 · 轻量化',train='DIV2K（教师 DFLIP）' if teacher else 'DIV2K',url='',
        note='由 CUST-Small EMA 压缩，局部注意力采用 24 维投影，单次整图重建并作一步低清域校正。详见轻量化页。',scores=values))


def main(check_only=False,required_arm=None):
    cfg=load('config.json')
    assert cfg['counts']==SETS and load('status.json')['stage']=='complete'
    assert sha('per_image.csv')==load('audit.json')['per_image_sha']
    graph=load('graphene_check.json')
    assert sha('graphene_light.csv')==graph['per_image_sha'] and graph['rows']==328
    params=dict(cfg['params'],Graphene=graph['params'],Bicubic=0)
    src=table('per_image.csv')
    gr=table('graphene_light.csv')
    assert len(src)==len(gr)==328
    rows=[]
    for r,u in zip(src,gr):
        assert r['id']==u['id'] and r['dataset']==u['dataset']
        a={k:float(v) if k not in ('id','dataset') else v for k,v in r.items()}
        a.update(Graphene_psnr=float(u['psnr']),Graphene_ssim=float(u['ssim']))
        rows.append(a)
    assert len({(r['dataset'],r['id']) for r in rows})==328
    assert all(sum(r['dataset']==k for r in rows)==n for k,n in SETS.items())
    models=[]
    for k,name,train,group,note,url in LOCAL:
        values={d:{m:float(np.mean([r[k+'_'+m] for r in rows if r['dataset']==d]))
                   for m in ('psnr','ssim')} for d in SETS}
        models.append(dict(id=k,name=name,params=params[k],group=group,train=train,note=note,
                           url=url,kind='local',scores=values))
    for k,name,num,train,group,note,url,s in PAPERS:
        assert len(s)==10
        values={d:dict(psnr=s[2*i],ssim=s[2*i+1]) for i,d in enumerate(SETS)}
        models.append(dict(id=k,name=name,params=num,group=group,train=train,note=note,
                           url=url,kind='paper',scores=values))
    for r in table('summary.csv'):
        m=next(x for x in models if x['id']==r['model'])
        assert all(math.isclose(m['scores'][r['dataset']][k],float(r[k]),abs_tol=1e-10) for k in ('psnr','ssim'))
    pairs=paired(rows)
    for arm in ARMS:
        add_student_results(rows,models,pairs,arm)
    completed=[arm for arm in reversed(ARMS) if arm+'_psnr' in rows[0]]
    if required_arm and required_arm not in completed:
        raise SystemExit(f'{required_arm} has no verified test.json, nothing published')
    if completed:
        next(m for m in models if m['id']=='EMA')['group']='、'.join(completed)+' 和 J 的起点'
    add_compact(rows,models,cfg,pairs)
    pub=dict(stage='complete',updated=datetime.datetime.now().isoformat(timespec='seconds'),processed=328,scale=4,
             datasets=[dict(name=d,n=n) for d,n in SETS.items()],models=models,
             note='双三次 ×4 · Y 通道 · 裁边 4 像素。DIV2K 的 100 张验证图不计入本表。',
             paired=[v for v in pairs if v['delta'] in ('J-EMA','J-Graphene','C296-EMA') or v['delta'].split('-')[0] in completed])
    if check_only:
        json.dumps([pub,rows],allow_nan=False)
        print('Verified without publishing',len(rows),'images,',len(pairs),'paired rows, local models:',
              [m['id'] for m in models if m['kind']=='local'])
        return
    csvfile(RUN/'all_per_image.csv',rows)
    csvfile(RUN/'paired.csv',pairs)
    csvfile(RUN/'comparison.csv',[dict(model=m['id'],name=m['name'],kind=m['kind'],params=m['params'],train=m['train'],
            **{d+'_'+key:m['scores'][d][key] for d in SETS for key in ('psnr','ssim')},source=m['url']) for m in models])
    save(PUB/'benchmark_per_image.json',rows)
    save(PUB/'benchmark_x4.json',pub)
    print('Published',len(rows),'images',len(models),'local and paper rows')
    for v in pub['paired']:
        if v['metric']=='psnr' and (v['delta'] in ('J-EMA','J-Graphene') or v['delta'].split('-')[0] in ARMS[1:]):print(v)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true',help='Verify inputs without writing or publishing')
    parser.add_argument('--arm',choices=ARMS,help='Require this result to be present, still including all verified runs')
    args=parser.parse_args()
    main(check_only=args.check_only,required_arm=args.arm)
