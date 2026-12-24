"""Check replication evidence using raw rows, then compare the same images across seeds."""
import argparse
import csv
import io
from pathlib import Path
import numpy as np
from x4_sub200_seed_eval import BASE, DATA, SEEDS, digest, read, rows, save, require

ROOT=BASE/'seeds'
LIMIT=.15

def audit(root=ROOT,partial=False):
    summary=read(root/'summary.json')
    seeds=summary['completed']
    require(len(seeds)>=2 and seeds==list(SEEDS[:len(seeds)]),'Expected prespecified seeds in order')
    require(partial or seeds==list(SEEDS),'Wait for all five runs')
    proto=read(root/'protocol.json')['protocol']
    require(not summary['original_included'] and summary['ddof']==1,'Replicate set')
    require(proto['seeds']==list(SEEDS),'Unexpected plan')
    ref=rows(BASE/'release/srelease/per_image.csv')
    index=[(r['dataset'],r['id']) for r in ref]
    require(len(set(index))==len(index)==328,'Reference image IDs')
    sets=np.array([r[0] for r in index])
    base=np.array([float(r['parent_fast']) for r in ref])
    results=[]
    proofs={}
    for seed in seeds:
        home=root/f's{seed}'
        freeze=read(home/'freeze.json')['record']
        require(freeze['protocol_sha']==digest(root/'protocol.json'),'Protocol changed')
        require(freeze['weights_sha']==digest(home/'ptv1357/initial.pt'),'Weights changed')
        require(read(home/'hybm/config.json')['sample']==read(BASE/'hybm/config.json')['sample'],'Calibration')
        require(read(home/'rt/config.json')['transition_start']['source_sha']==digest(home/'b2/ema_041000.pt'),'Transition')
        require(read(home/'ptv1357/config.json')['spec']==read(BASE/'selection/sfreeze.json')['spec'],'Target architecture')
        hashes={}
        for name,count in proto['updates'].items():
            stage=home/name
            status=read(stage/'status.json')
            require(status['stage']=='complete' and status['step']==count,(seed,name,'updates'))
            require(freeze['config'][name]==digest(stage/'config.json'),(seed,name,'config'))
            ckpt=stage/f'ema_{count:06d}.pt'
            hashes[name]=digest(ckpt)
            require(hashes[name]==read(stage/'valid.json')[-1]['sha'],(seed,name,'EMA'))
            train=rows(stage/'loss.csv')
            seq=[int(x['step']) for x in train]
            require(seq==[1,*range(100,count+1,100)],(seed,name,'missing or duplicate training steps'))
            require(np.isfinite([float(x['loss']) for x in train]).all(),(seed,name,'invalid loss'))
            if name!='b1':
                loc=stage/'locations.npy'
                samples=np.load(loc,allow_pickle=False,mmap_mode='r')
                require(samples.shape==(count,status['cfg']['batch'],4),(seed,name,'crop log'))
                hashes[name+'_locations']=digest(loc)
        item=read(home/'result.json')
        hashes['weights']=item['tensor_sha']
        hashes['test']=digest(home/'test.csv')
        require(hashes['test']==item['csv_sha'] and item['weights_sha']==freeze['weights_sha'],'Scores changed')
        proofs[seed]=hashes
        test=rows(home/'test.csv')
        require([(r['dataset'],r['id']) for r in test]==index,'Misaligned images')
        require(np.array_equal([float(r['parent_fast']) for r in test],base),'Parent differs')
        x=base-np.array([float(r['psnr']) for r in test])
        require(np.isfinite(x).all() and np.array_equal(x,[float(r['loss']) for r in test]),'Image loss mismatch')
        results.append(x)
    for k in proofs[seeds[0]]:
        require(len({v[k] for v in proofs.values()})==len(seeds),'Duplicate artifact '+k)
    x=np.array(results)
    byset={ds:x[:,sets==ds].mean(axis=1) for ds in DATA}
    macro=np.stack(list(byset.values())).mean(axis=0)
    micro=x.mean(axis=1)
    for key,arr in {**byset,'macro':macro,'pooled':micro}.items():
        stat=summary['stats'][key]['loss']
        require(np.allclose([arr.mean(),arr.std(ddof=1)],[stat['mean'],stat['std']],atol=1e-12,rtol=0),key)
    print('Verified seeds',seeds,'macro',macro.mean(),macro.std(ddof=1),'pooled',micro.mean(),micro.std(ddof=1))
    bad=(x>=LIMIT).sum(axis=0)
    print('Single-image counts by number of losses >=0.15',np.bincount(bad,minlength=len(seeds)+1))
    if seeds!=list(SEEDS):return
    buf=io.StringIO(newline='')
    writer=csv.writer(buf)
    header=['dataset','id',*[f'loss_s{i}' for i in seeds],'mean_dB','sample_std_dB','min_dB','max_dB','n_loss_ge_0.15']
    writer.writerow(header)
    persistent=[]
    for (ds,key),v,n in zip(index,x.T,bad):
        row=[ds,key,*v,v.mean(),v.std(ddof=1),v.min(),v.max(),n]
        writer.writerow(row)
        if n==len(seeds):persistent.append(row)
    save(root/'image_stability.csv',buf.getvalue())
    buf=io.StringIO(newline='')
    writer=csv.writer(buf)
    writer.writerow(header)
    writer.writerows(sorted(persistent,key=lambda r:-r[2+len(seeds)]))
    save(root/'persistent_losses.csv',buf.getvalue())
    save(root/'audit.json',dict(protocol=digest(root/'protocol.json'),runs=proofs,paired_rows=328,
         persistent_losses=len(persistent),persistent_sha=digest(root/'persistent_losses.csv'),
         csv_sha=digest(root/'image_stability.csv'),summary_sha=digest(root/'summary.json'),
         all_seeds_all_sets=bool(np.max(list(byset.values()))<LIMIT),
         macro_below_005=bool(macro.mean()<.05),sd_below_001=bool(macro.std(ddof=1)<.01)))
    old=summary['original']['macro']['loss']
    doc=['# CUST-S ×4 训练稳定性复核','',
         f'五集等权 PSNR 损失为 **{macro.mean():.5f} ± {macro.std(ddof=1):.5f} dB**，五次范围为 {macro.min():.5f} 到 {macro.max():.5f} dB。原 S 版单次损失为 {old:.5f} dB，两者相差 {abs(old-macro.mean()):.5f} dB。',
         '',f'每张图等权时，损失为 {micro.mean():.5f} ± {micro.std(ddof=1):.5f} dB。以上标准差反映在固定起始权重、固定校准图块和相同 328 张测试图上的训练波动，分母为 4。',
         '','## 各测试集和单图的一致性','',
         '单图损失低于 0.15 dB 计为达标。下表按每张图在五次训练中达标的次数分类。前两列损失范围均基于整套测试集的平均值。','',
         '| 测试集 | 最小均值 dB | 最大均值 dB | 五次均达标的图 | 部分达标的图 | 五次均未达标的图 |',
         '|---|---:|---:|---:|---:|---:|']
    for ds,v in byset.items():
        b=bad[sets==ds]
        doc.append(f'| {ds} | {v.min():.5f} | {v.max():.5f} | {(b==0).sum()} | {((b>0)&(b<5)).sum()} | {(b==5).sum()} |')
    doc += [f'| 合计 | — | — | {(bad==0).sum()} | {((bad>0)&(bad<5)).sum()} | {(bad==5).sum()} |',
            '',f'共有 {len(persistent)} 张图在五次训练中均损失至少 0.15 dB。[明细按平均损失降序排列](persistent_losses.csv)。',
            '','## 核对方法','',
            '根据 5 个独立权重、30 份训练日志、各阶段的验证检查点及 25 份整图采样记录核对。每个阶段的种子间检查点均不同，记录的整图采样序列也各不相同。第一阶段采用缓存图块。',
            '', '从同序逐图 PSNR 重新计算 5 × 328 个成对差值，与汇总文件中的均值及样本标准差交叉核验。训练全程使用相同的八块参照。原 S 版仅为外部对照，不加入统计。',
            '','[每次测试结果](summary.md) · [跨种子逐图记录](image_stability.csv) · [核验记录](audit.json) · [实验方法](README.md)','']
    save(root/'stability.md','\n'.join(doc))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true',help='Check completed runs during training without writing a partial report.')
    audit(partial=p.parse_args().partial)
