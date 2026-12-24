"""Publish completed non-JEPA DIV2K runs without updating any network."""
import shutil
import torch
from x4_four_eval import ROOT,PARAMS,PUB,read,tr,update
from x4_four_benchmark import record


def publish():
    current=read(ROOT/'pair02/status.json')
    assert current['stage']=='paused' and current['step']==5667
    assert torch.load(ROOT/'pair02/last.pt',map_location='cpu',weights_only=True)['step']==current['step']
    assert read(ROOT/'live.json')['stage']=='replica_paused'
    group=[('前四块直接截取','prune/cut_1234.pt'),('筛选四块直接裁剪','prune/cut_1278.pt'),
           ('卷积校准','ridge/ridge_1278.pt'),('筛选后普通微调','pair01/plain_008000.pt'),
           ('校准后普通微调','ridge01/ema_008000.pt')]
    ref=read(ROOT/'prune/valid.json')[0]
    rows=[dict(title='八块原版',params=296013,psnr=ref['reference'],ssim=ref['ssim_ref'],delta=0.,n=100)]
    for title,path in group:
        info=record(path)
        item=next(r for r in read((ROOT/path).parent/'valid.json') if r['tag']==(ROOT/path).stem)
        rows.append(dict(title=title,params=PARAMS,psnr=info['validation'],ssim=item['ssim'],delta=item['delta'],n=item['n']))
    assert max(rows[1:],key=lambda x:x['psnr'])==rows[-1]
    dest=ROOT/'validation_export'
    assert tr.digest(dest/'four_x4.pt')==info['sha']==tr.digest(ROOT/'ridge01/ema_008000.pt')
    assert tr.digest(PUB.parent/'four/CUST-181K-x4-DIV2K.zip')==tr.digest(dest/'CUST-181K-x4.zip')
    tr.write_rows(dest/'div2k_results.csv',rows)
    shutil.copyfile(dest/'div2k_results.csv',PUB.parent/'four/div2k_results.csv')
    z=dict(rows=rows,sha=info['sha'],paused_at=current['step'],dataset='DIV2K validation 0801 to 0900')
    tr.atomic_json(dest/'report.json',z)
    update(paused_result=z)
    print('Verified',rows[-1]['psnr'],rows[-1]['delta'],rows[-1]['ssim']-rows[0]['ssim'],info['sha'])


if __name__=='__main__':publish()
