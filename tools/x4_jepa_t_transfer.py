"""Paired diagnostics between adjacent auxiliary weights on fixed targets and masks."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[1]/'runs'/'x4'
PRIOR={'T':'S','T2':'T','T3':'T2'}

def rows(root,name):
    with (root/name).open(encoding='utf-8-sig',newline='') as file:
        return list(csv.DictReader(file))

def main(arm='T'):
    ref=PRIOR[arm]
    folders=[BASE/('jepa_'+name.lower())/'analysis' for name in (ref,arm)]
    s,t=(rows(root,'context.csv') for root in folders)
    assert len(s)==len(t)==100 and len({r['id'] for r in s})==100
    for a,b in zip(s,t,strict=True):
        assert all(a[k]==b[k] for k in ['id','donor_id','teacher_psnr','EMA_psnr'])
    result={'n':100,'seed':2304,'reps':20000,'units':'25 groups of four images'}
    idx=np.random.default_rng(2304).integers(0,25,(20000,25))
    for label,sk,tk in [('meda','meda_matched','meda_matched'),('center','center_matched','center_matched'),
                        ('crop_psnr',ref+'_psnr',arm+'_psnr')]:
        a=np.array([float(r[sk]) for r in s])
        b=np.array([float(r[tk]) for r in t])
        d=b-a
        lo,hi=np.quantile(d.reshape(25,4).mean(1)[idx].mean(1),[.025,.975])
        result[label]={ref:a.mean(),arm:b.mean(),arm+'_minus_'+ref:d.mean(),'low':lo,'high':hi,
                       'reduced':int((d<0).sum()),'increased':int((d>0).sum())}
    s,t=(rows(root,'grad.csv') for root in folders)
    assert len(s)==len(t)==40
    for a,b in zip(s,t,strict=True):
        assert (a['step'],a['batch'])==(b['step'],b['batch'])
        if a['step']=='0':
            assert abs(float(b['ratio'])/float(a['ratio'])-(10 if arm=='T' else 2))<1e-4
            assert abs(float(b['aux'])-float(a['aux']))<1e-6
    for name,records in [(ref,s),(arm,t)]:
        v=np.array([float(r['ratio']) for r in records if r['step']=='500'])
        assert len(v)==20
        result[name+'_grad']=dict(median=np.median(v),min=v.min(),max=v.max(),
            below_5=int((v<.05).sum()),in_5_10=int(((v>=.05)&(v<=.10)).sum()),above_10=int((v>.1).sum()))
    result['median_ratio_change']=result[arm+'_grad']['median']/result[ref+'_grad']['median']
    text=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)
    (folders[1]/'transfer.json').write_text(text,encoding='utf8')
    print(text)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',choices=tuple(PRIOR),default='T')
    main(parser.parse_args().arm)
