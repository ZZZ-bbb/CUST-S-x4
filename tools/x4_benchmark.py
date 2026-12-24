"""Locked, full-image x4 evaluation. Test labels are used only for scoring."""
import datetime,json,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import cv2
from train_x4 import RUN,MAN,ROOT,read_csv,write_rows,atomic_json,require,digest,metrics
from sr_data import decode
from audit_bicubic import scores
import x4_cust_ref as ref
from x4_cust_dino import network,tensor,MODEL,SHA
import x4_external_ref as ext
import cust_windows

OUT=RUN/'benchmark_x4'
SIZE=dict(Set5=5,Set14=14,BSD100=100,Urban100=100,Manga109=109)
J=RUN/'jepa_j'/'J_000500.pt'
JHASH='b6ba1427927d0da9d9032616dd195294d4ffe0bb1e596fffeb9f84a61dac647f'
MODES=['J','EMA','CUST',*ext.WEIGHTS]
def load_images(row):
    lr,hr=(decode((ROOT/row[k]).read_bytes()) for k in ('lr','hr'))
    h,w=lr.shape[:2]
    require([h,w,hr.shape[0],hr.shape[1],4*h,4*w]==[int(row[f]) for f in (
        'lr_height','lr_width','hr_height','hr_width','gt_height','gt_width')],row['id'])
    return lr,hr[:h*4,:w*4]

def check_manifest():
    rows=[r for r in read_csv(MAN/'test.csv') if r['scale']=='4']
    require(len(rows)==sum(SIZE.values())==len({(r['dataset'],r['id']) for r in rows}),'test count')
    for name,n in SIZE.items():require(sum(r['dataset']==name for r in rows)==n,'wrong test set')
    div=[r for split in ('train','valid') for r in read_csv(MAN/(split+'_x4.csv'))]
    require(len(div)==900,'DIV2K')
    for k in ('hr','lr'):
        files={r[k+'_sha256'] for r in rows}
        require(len(files)==328 and not files.intersection(r[k+'_sha256'] for r in div),'duplicate or DIV2K overlap')
        for r in rows:
            require(r['split']=='test' and r[k].startswith('test/'+r['dataset']+'/') and
                    digest(ROOT/r[k])==r[k+'_sha256'],r[k])
    return rows

def summarize(rows,keys):
    result=[]
    for dataset,n in SIZE.items():
        selected=[r for r in rows if r['dataset']==dataset]
        if len(selected)!=n:continue
        for k in keys:
            a=np.array([[r[k+'_psnr'],r[k+'_ssim']] for r in selected],np.float64)
            require(np.isfinite(a).all() and (a[:,0]>0).all() and (a[:,1]<=1).all(),'invalid metric')
            result.append(dict(dataset=dataset,n=n,model=k,psnr=float(a[:,0].mean()),ssim=float(a[:,1].mean())))
    return result

@torch.inference_mode()
def main():
    start=time.monotonic()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    require(digest(J)==JHASH and digest(MODEL)==SHA,'weights')
    state=torch.load(J,map_location='cpu',weights_only=True)
    require(state['step']==500 and state['mode']=='J','locked J')
    src=torch.load(MODEL,map_location='cpu',weights_only=True)
    nets={k:network() for k in MODES[:3]}
    nets['J'].load_state_dict(state['params'],strict=True)
    nets['CUST'].load_state_dict(src['params'],strict=True)
    weights={k:ext.load(k,'cuda') for k in ext.WEIGHTS}
    params={k:sum(p.numel() for p in net.parameters()) for k,net in nets.items()}
    params.update({k:sum(p.numel() for p in w.values()) for k,w in weights.items()})
    hashes=dict(J=JHASH,EMA=SHA,CUST=SHA,**{k:w[2] for k,w in ext.WEIGHTS.items()})
    manifest=check_manifest()
    bic={(r['dataset'],r['id']):r for r in read_csv(MAN/'bicubic_per_image.csv') if r['scale']=='4'}
    require(len(bic)==328 and all(float(r['lr_max_abs'])==0 for r in bic.values()),'LR bicubic')
    split=dict(train_sha=digest(MAN/'train_x4.csv'),valid_sha=digest(MAN/'valid_x4.csv'),test_sha=digest(MAN/'test.csv'))
    cfg=dict(scale=4,params=params,hashes=hashes,counts=SIZE,split=split,keys={'J':'params','EMA':'params_ema','CUST':'params'},
             precision='FP32, no TF32',ensemble=False,metric='8-bit RGB, shave 4, Y PSNR and 11x11 sigma 1.5 SSIM, float64',
             device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    atomic_json(OUT/'config.json',cfg)
    original=ref.patch_divide,ref.patch_reverse
    cust_windows.install()
    all_rows=[]
    checks=[]
    out=OUT/'per_image.csv'
    def log(stage):
        atomic_json(OUT/'status.json',dict(stage=stage,updated=datetime.datetime.now().isoformat(timespec='seconds'),
                  processed=len(all_rows),n=328,seconds=round(time.monotonic()-start,2)))
    log('running')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name,n in SIZE.items():
            group=[r for r in manifest if r['dataset']==name]
            for i,r in enumerate(group,1):
                low,y=load_images(r)
                x=tensor(low)/255.
                vals={}
                row=dict(dataset=name,id=r['id'])
                b=bic[name,r['id']]
                row.update(Bicubic_psnr=float(b['y_psnr']),Bicubic_ssim=float(b['y_ssim']))
                for k in MODES:
                    pred=nets[k](x) if k in nets else ext.infer(k,weights[k],x)
                    if i==1 and k=='J':
                        ref.patch_divide,ref.patch_reverse=original
                        try:require(torch.equal(pred,nets[k](x)),'fast and original inference differ')
                        finally:cust_windows.install()
                    sr=pred.clamp(0,1).mul(255).round()
                    require(sr.shape==(1,3,*y.shape[:2]),'shape')
                    rgb=sr[0].permute(1,2,0).byte().cpu().numpy()
                    vals[k]=pool.submit(scores,y,rgb,4)
                    if i in (1,n):
                        p,s=metrics(tensor(y),sr).tolist()
                        a,c=vals[k].result()
                        checks.append(dict(dataset=name,id=r['id'],model=k,psnr_abs=abs(p-a),ssim_abs=abs(s-c)))
                for k,f in vals.items():
                    p,s=f.result()
                    row[k+'_psnr']=p
                    row[k+'_ssim']=s
                all_rows.append(row)
                if i%20==0 or i==n:
                    print(name,i,'/',n,'total',len(all_rows),'time',round(time.monotonic()-start,1),flush=True)
                    log('running')
            write_rows(out,all_rows)
            result=summarize(all_rows,MODES+['Bicubic'])
            write_rows(OUT/'summary.csv',result)
            write_rows(OUT/'metric_check.csv',checks)
            print([a for a in result if a['dataset']==name and a['model'] in nets],flush=True)
    require(len(all_rows)==328 and len(checks)==60 and digest(J)==JHASH and digest(MODEL)==SHA,'audit')
    audit=dict(n=len(all_rows),per_image_sha=digest(out),keys=MODES,metric_checks=len(checks),
               max_psnr_error=max(c['psnr_abs'] for c in checks),max_ssim_error=max(c['ssim_abs'] for c in checks),
               test_files_checked=656,div2k_file_hash_overlap=0,original_replay=5,peak_bytes=torch.cuda.max_memory_allocated())
    require(audit['max_psnr_error']<.0001 and audit['max_ssim_error']<.0002,'metric mismatch')
    atomic_json(OUT/'audit.json',audit)
    print('verified',audit,flush=True)
    log('complete')

if __name__=='__main__':main()
