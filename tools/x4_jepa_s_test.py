"""Test only the prespecified step-500 S student on the locked x4 benchmark.

py -3.11 -B -u tools/x4_jepa_s_test.py
py -3.11 -B tools/x4_jepa_s_test.py --check-only  # CPU, no inference or writes
"""
import sys
sys.dont_write_bytecode=True
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
import x4_benchmark as b
from x4_benchmark import (SIZE,torch,cv2,np,read_csv,write_rows,digest,require,atomic_json,
                          MAN,tensor,metrics,scores,load_images,ref,cust_windows)

RUN=b.RUN/"jepa_s"
OUT=RUN/"analysis"
S=RUN/"S_000500.pt"
MODELS=("S","J","EMA")
METRICS=("psnr","ssim")
N,SEED,REPS=sum(SIZE.values()),2304,20000
LOCK={
    "audit.json":"1f80d8286f8df60e754a0ec53cd15f37900bd69819e949e40d931396654d38e7",
    "config.json":"b33667817255cf058d9928027bf6a6c29bc345ce5dab595bfaef7b3518bf5200",
    "per_image.csv":"dab18433ae51d565af3b9fa991a4eac340640fedf189ddbf4cf1f377873e4066",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def key(r):
    return r["dataset"],r["id"]


def verify_sources():
    for name,expected in LOCK.items():
        require(digest(b.OUT/name)==expected,("changed benchmark file",name))
    require(digest(b.J)==b.JHASH and digest(b.MODEL)==b.SHA,"reference weights")
    cfg=load(b.OUT/"config.json")
    audit=load(b.OUT/"audit.json")
    require(audit["per_image_sha"]==LOCK["per_image.csv"] and audit["n"]==N==328
            and audit["test_files_checked"]==2*N and audit["div2k_file_hash_overlap"]==0
            and audit["original_replay"]==5 and audit["metric_checks"]==60
            and audit["max_psnr_error"]<.0001 and audit["max_ssim_error"]<.0002,"old audit")
    require(cfg["hashes"]["J"]==b.JHASH and cfg["hashes"]["EMA"]==b.SHA
            and cfg["keys"]["J"]=="params" and cfg["keys"]["EMA"]=="params_ema"
            and cfg["counts"]==SIZE and cfg["scale"]==4 and not cfg["ensemble"],"reference protocol")
    require(cfg["split"]==dict(train_sha=digest(MAN/"train_x4.csv"),
            valid_sha=digest(MAN/"valid_x4.csv"),test_sha=digest(MAN/"test.csv")),"changed manifest")
    experiment=load(RUN/"config.json")
    require(experiment["steps"]==500 and experiment["params"]==cfg["params"]["J"]==309213
            and experiment["base_sha"]==b.SHA and experiment["scale"]==4
            and experiment["train_sha"]==cfg["split"]["train_sha"]
            and experiment["validation_sha"]==cfg["split"]["valid_sha"],"S configuration")
    return cfg


def references():
    cfg=verify_sources()
    manifest=b.check_manifest()
    ordered=[r for name in SIZE for r in manifest if r["dataset"]==name]
    baseline=read_csv(b.OUT/"per_image.csv")
    require(len(ordered)==N and list(map(key,ordered))==list(map(key,baseline)),"image order")
    bic=[r for r in read_csv(MAN/"bicubic_per_image.csv") if r["scale"]=="4"]
    require(len(bic)==N and set(map(key,bic))==set(map(key,ordered))
            and all(float(r["lr_max_abs"])==0 for r in bic),"bicubic LR mismatch")
    rows=[]
    for r in baseline:
        row=dict(dataset=r["dataset"],id=r["id"])
        for arm in ("J","EMA"):
            for m in METRICS:
                k=arm+"_"+m
                row[k]=float(r[k])
        rows.append(row)
    require(len(b.summarize(rows,["J","EMA"]))==10,"old scores")
    return cfg,ordered,rows


def paired(rows,comparisons=(("S","J"),("S","EMA"))):
    # Keep the same within-stratum draw order as dashboard/benchmark_x4.py.
    rng=np.random.default_rng(SEED)
    groups={k:[r for r in rows if r["dataset"]==k] for k in SIZE}
    require(len(rows)==N==len(set(map(key,rows))) and
            all(len(groups[k])==n for k,n in SIZE.items()),"paired coverage")
    draws={k:rng.integers(0,n,size=(REPS,n)) for k,n in SIZE.items()}
    result=[]
    def record(k,d,means):
        lo,hi=np.quantile(means,[.025,.975])
        result.append(dict(dataset=k,delta=a+"-"+other,metric=m,n=len(d),mean=float(d.mean()),
                           lo=float(lo),hi=float(hi),median=float(np.median(d)),wins=int((d>0).sum()),
                           ties=int((d==0).sum()),losses=int((d<0).sum())))
    for a,other in comparisons:
        for m in METRICS:
            total=np.zeros(REPS)
            parts=[]
            for k,group in groups.items():
                d=np.array([r[a+"_"+m]-r[other+"_"+m] for r in group],dtype=np.float64)
                require(np.isfinite(d).all(),"invalid paired metric")
                sums=d[draws[k]].sum(axis=1)
                record(k,d,sums/len(d))
                total+=sums
                parts.append(d)
            record("all_328",np.concatenate(parts),total/N)
    return result


def summarize(rows):
    summary=b.summarize(rows,MODELS)
    require(len(summary)==15 and len(rows)==N,"summary coverage")
    for model in MODELS:
        means={m:float(np.mean([r[model+"_"+m] for r in rows])) for m in METRICS}
        summary.append(dict(dataset="all_328",n=N,model=model,**means))
    for r in rows:
        for model in ("J","EMA"):
            for m in METRICS:
                r[f"S_minus_{model}_{m}"]=r["S_"+m]-r[model+"_"+m]
    return summary


@torch.inference_mode()
def evaluate(manifest,rows):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    state=torch.load(S,map_location="cpu",weights_only=True)
    require(state["mode"]=="S" and state["step"]==500,"only locked S step 500")
    net=b.network()
    net.load_state_dict(state["params"],strict=True)
    original=ref.patch_divide,ref.patch_reverse
    require(all(f.__module__=="x4_cust_ref" for f in original),"original CUST windows unavailable")
    checks,replays=[],[]
    count=0
    cust_windows.install()
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for name,n in SIZE.items():
                for i in range(1,n+1):
                    r,row=manifest[count],rows[count]
                    require(key(r)==key(row) and name==r["dataset"],"paired identity")
                    lr,y=load_images(r)
                    x=tensor(lr)/255.
                    pred=net(x)
                    if i==1:
                        ref.patch_divide,ref.patch_reverse=original
                        try:
                            require(torch.equal(pred,net(x)),("original CUST differs",key(r)))
                            replays.append(key(r))
                        finally:
                            cust_windows.install()
                    sr=pred.clamp(0,1).mul(255).round()
                    require(sr.shape==(1,3,*y.shape[:2]) and torch.isfinite(pred).all().item(),key(r))
                    rgb=sr[0].permute(1,2,0).byte().cpu().numpy()
                    task=pool.submit(scores,y,rgb,4)
                    if i in (1,n):
                        p,s=metrics(tensor(y),sr).tolist()
                        a,c=task.result()
                        require(abs(p-a)<.0001 and abs(s-c)<.0002,("metric check",key(r)))
                        checks.append(dict(dataset=name,id=r["id"],psnr_abs=abs(p-a),ssim_abs=abs(s-c)))
                    p,s=task.result()
                    row.update(S_psnr=float(p),S_ssim=float(s))
                    count+=1
                    del pred,sr
                    if i%20==0 or i==n:
                        print(name,i,"/",n,"total",count,flush=True)
    finally:
        ref.patch_divide,ref.patch_reverse=original
    require(count==N and len(checks)==10 and len(replays)==5,"coverage")
    return dict(n=N,metric_checks=len(checks),checks=checks,max_psnr_error=max(c["psnr_abs"] for c in checks),
                max_ssim_error=max(c["ssim_abs"] for c in checks),test_files_checked=2*N,
                div2k_file_hash_overlap=0,original_replay=len(replays),replayed=replays,
                peak_bytes=torch.cuda.max_memory_allocated())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only",action="store_true",help="verify reference inputs only on CPU")
    parser.add_argument("--sha256",help="expected digest of the locked S_000500.pt")
    args=parser.parse_args()
    start=time.monotonic()
    if not args.check_only:
        sha=digest(S)
        if args.sha256:
            require(sha==args.sha256.lower(),"unexpected S digest")
        if (OUT/"test.json").exists():
            require(load(OUT/"test.json")["hashes"]["S"]==sha,"different S already scored")
        print("Locked S_000500.pt",sha,flush=True)
    cfg,manifest,rows=references()
    if args.check_only:
        print("Verified benchmark inputs, 328 pairs. Prior J-EMA paired results:")
        print([r for r in paired(rows,[("J","EMA")]) if r["dataset"]=="all_328"])
        return
    audit=evaluate(manifest,rows)
    summary=summarize(rows)
    comparisons=paired(rows)
    require(digest(S)==sha and cfg==verify_sources(),"source changed during scoring")
    OUT.mkdir(parents=True,exist_ok=True)
    for name,records in (("per_image",rows),("summary",summary),("paired",comparisons)):
        path=OUT/f"test_{name}.csv"
        write_rows(path,records)
        audit[name+"_sha"]=digest(path)
    audit.update(reference_sha256=LOCK,training_config_sha=digest(RUN/"config.json"),
                 seconds=time.monotonic()-start,passed=True)
    result=dict(n=N,step=500,scale=4,counts=SIZE,summary=summary,paired=comparisons,audit=audit,
                hashes=dict(S=sha,J=b.JHASH,EMA=b.SHA),keys=dict(S="params",J="params",EMA="params_ema"),
                params=309213,precision=cfg["precision"],ensemble=False,metric=cfg["metric"],
                split=cfg["split"],device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                bootstrap=dict(seed=SEED,reps=REPS,confidence=.95,unit="image",stratified=True,
                               method="paired percentile, fixed dataset counts, equal weight per image"))
    atomic_json(OUT/"test.json",result)
    print("Verified",N,"images",flush=True)
    for pair in comparisons:
        if pair["dataset"]=="all_328":
            print(pair,flush=True)


if __name__=="__main__":
    main()
