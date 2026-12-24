"""Score one fixed step-500 student against all earlier arms on the locked x4 pairs.

py -3.11 -B tools/x4_jepa_t_test.py [--arm T|T2|T3] --check-only
py -3.11 -B -u tools/x4_jepa_t_test.py [--arm T|T2|T3] [--sha256 CHECKPOINT_SHA256]
"""
import argparse
import sys
import time
sys.dont_write_bytecode=True

import x4_benchmark as b
import x4_jepa_s_test as previous
from x4_benchmark import (SIZE,torch,cv2,np,read_csv,write_rows,digest,require,atomic_json,
                          tensor,metrics,scores,load_images,ref,cust_windows)
from x4_jepa_s_test import N,SEED,REPS,LOCK,METRICS,load,key,paired

WEIGHTS={"S":.0005,"T":.005,"T2":.01,"T3":.02}
ARMS=tuple(WEIGHTS)
LOCKED_TABLES={
    "S":"722898a0fb7c16e553a14ddf9a38b7dcece17160f1262bd86b01f7de5631895a",
    "T":"03bbe71728ee0950c079aff4a835d6016690041556059bfceaf1ad5053a7c0dc",
}


def run(arm):
    return b.RUN/("jepa_"+arm.lower())


def controls(arm):
    return (*reversed(ARMS[:ARMS.index(arm)]),"J","EMA")


def comparisons(arm):
    return [(arm,k) for k in controls(arm)]


def verify_controls(arm,cfg,rows=None):
    """Check the complete history up to this arm, never a later experiment."""
    base=load(previous.RUN/"config.json")
    locks={}
    hashes={"J":b.JHASH,"EMA":b.SHA}
    keys={"J":"params","EMA":"params_ema"}
    for model in ARMS[:ARMS.index(arm)]:
        folder=run(model)/"analysis"
        test=load(folder/"test.json")
        a=test["audit"]
        require(a["passed"] and test["step"]==500 and test["n"]==a["n"]==N and test["params"]==309213
                and a["test_files_checked"]==2*N and a["div2k_file_hash_overlap"]==0
                and a["metric_checks"]==10 and a["original_replay"]==5
                and a["max_psnr_error"]<.0001 and a["max_ssim_error"]<.0002,model+" audit")
        hashes[model]=digest(run(model)/f"{model}_000500.pt")
        keys[model]="params"
        if model=="S" or (folder/"audit.json").is_file():
            archive=load(folder/"audit.json")
            require(archive["passed"] and archive["student_params"]==309213 and
                    archive["export_sha256"][model]==hashes[model],model+" training audit")
        require(test["hashes"]==hashes and test["keys"]==keys,model+" checkpoints")
        config=run(model)/"config.json"
        require(digest(config)==a["training_config_sha"] and load(config)==dict(base,aux_weight=WEIGHTS[model]),
                model+" training configuration")
        require(all(test[k]==cfg[k] for k in ("scale","counts","precision","metric","split","ensemble"))
                and a["reference_sha256"]==LOCK and all(a[k]==v for k,v in locks.items()),model+" test protocol")
        if model in LOCKED_TABLES:
            require(a["per_image_sha"]==LOCKED_TABLES[model],model+" changed archived table")
        for name in ("per_image","summary","paired"):
            path=folder/f"test_{name}.csv"
            require(digest(path)==a[name+"_sha"],("changed scores",path))
        locks[model.lower()+"_test_sha"]=digest(folder/"test.json")
        locks[model.lower()+"_per_image_sha"]=a["per_image_sha"]
        if rows is not None:
            source=read_csv(folder/"test_per_image.csv")
            require(list(map(key,rows))==list(map(key,source)),model+" test IDs or order")
            for row,other in zip(rows,source):
                for m in METRICS:
                    for k in controls(model):
                        col=k+"_"+m
                        require(row[col]==float(other[col]),("control mismatch",key(row),k,m))
                    row[model+"_"+m]=float(other[model+"_"+m])
            require(summarize([dict(r) for r in rows],model)==test["summary"],model+" averages")
            require(paired(rows,comparisons(model))==test["paired"],model+" bootstrap")
    target=run(arm)/"config.json"
    require(load(target)==dict(base,aux_weight=WEIGHTS[arm]),arm+" must differ only by auxiliary weight")
    locks["training_config_sha"]=digest(target)
    return test,locks


def references(arm="T"):
    # Reuse the full manifest, 656 file hashes, pair order and original J / EMA locks.
    cfg,manifest,rows=previous.references()
    test,locks=verify_controls(arm,cfg,rows)
    return cfg,manifest,rows,test,locks


def summarize(rows,arm="T"):
    models=(arm,*controls(arm))
    summary=b.summarize(rows,models)
    require(len(summary)==len(SIZE)*len(models) and len(rows)==N,"summary coverage")
    for model in models:
        means={m:float(np.mean([r[model+"_"+m] for r in rows])) for m in METRICS}
        summary.append(dict(dataset="all_328",n=N,model=model,**means))
    for row in rows:
        for k in controls(arm):
            for m in METRICS:
                row[f"{arm}_minus_{k}_{m}"]=row[arm+"_"+m]-row[k+"_"+m]
    return summary


@torch.inference_mode()
def evaluate(manifest,rows,arm="T"):
    # The earlier S evaluator hard-codes S's checkpoint and columns. Keep its
    # module untouched and share the underlying x4 benchmark functions instead.
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    state=torch.load(run(arm)/f"{arm}_000500.pt",map_location="cpu",weights_only=True)
    require(state["mode"]==arm and state["step"]==500,f"only {arm} step 500")
    net=b.network()
    net.load_state_dict(state["params"],strict=True)
    checks,replays=[],[]
    original=ref.patch_divide,ref.patch_reverse
    require(all(f.__module__=="x4_cust_ref" for f in original),"original CUST windows unavailable")
    cust_windows.install()
    try:
        seen=dict.fromkeys(SIZE,0)
        for n,(item,row) in enumerate(zip(manifest,rows,strict=True),1):
            require(key(item)==key(row),"paired identity")
            name=item["dataset"]
            seen[name]+=1
            lr,y=load_images(item)
            x=tensor(lr)/255.
            pred=net(x)
            if seen[name]==1:
                ref.patch_divide,ref.patch_reverse=original
                try:
                    require(torch.equal(pred,net(x)),("original CUST differs",key(item)))
                    replays.append(key(item))
                finally:
                    cust_windows.install()
            sr=pred.clamp(0,1).mul(255).round()
            require(sr.shape==(1,3,*y.shape[:2]) and torch.isfinite(pred).all().item(),key(item))
            rgb=sr[0].permute(1,2,0).byte().cpu().numpy()
            p,s=map(float,scores(y,rgb,4))
            row[arm+"_psnr"],row[arm+"_ssim"]=p,s
            if seen[name] in (1,SIZE[name]):
                pp,ss=metrics(tensor(y),sr).tolist()
                require(abs(p-pp)<.0001 and abs(s-ss)<.0002,("metric check",key(item)))
                checks.append(dict(dataset=name,id=item["id"],psnr_abs=abs(p-pp),ssim_abs=abs(s-ss)))
            if seen[name]%20==0 or seen[name]==SIZE[name]:
                print(name,seen[name],"/",SIZE[name],"total",n,flush=True)
            del pred,sr
    finally:
        ref.patch_divide,ref.patch_reverse=original
    require(seen==SIZE and len(checks)==10 and len(replays)==5,"coverage")
    return dict(n=N,metric_checks=len(checks),checks=checks,max_psnr_error=max(c["psnr_abs"] for c in checks),
                max_ssim_error=max(c["ssim_abs"] for c in checks),test_files_checked=2*N,
                div2k_file_hash_overlap=0,original_replay=len(replays),replayed=replays,
                peak_bytes=torch.cuda.max_memory_allocated())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=ARMS[1:],default="T")
    parser.add_argument("--check-only",action="store_true",help="CPU-only verification, no inference or writes")
    parser.add_argument("--sha256",help="expected digest of the chosen step-500 checkpoint")
    args=parser.parse_args()
    start=time.monotonic()
    arm=args.arm
    path=run(arm)/f"{arm}_000500.pt"
    out=run(arm)/"analysis"
    if args.sha256 or not args.check_only:
        sha=digest(path)
        if args.sha256:
            require(sha==args.sha256.lower(),f"unexpected {arm} digest")
        if (out/"test.json").is_file():
            require(load(out/"test.json")["hashes"][arm]==sha,f"different {arm} already scored")
        print("Locked",path.name,sha,flush=True)
    cfg,manifest,rows,prior,locks=references(arm)
    if args.check_only:
        # Copy the immediate predecessor in memory. All older paired contrasts
        # must be exactly reproduced and the copied arm must tie on every image.
        predecessor=controls(arm)[0]
        trial=[{**r,**{arm+"_"+m:r[predecessor+"_"+m] for m in METRICS}} for r in rows]
        stats=paired(trial,comparisons(arm))
        nctrl=len(controls(arm))
        require(len(summarize(trial,arm))==6*(nctrl+1) and len(stats)==12*nctrl,"test schema")
        equal=arm+"-"+predecessor
        require(all(r["ties"]==r["n"] and r["mean"]==r["lo"]==r["hi"]==0
                    for r in stats if r["delta"]==equal),"identity control")
        require([dict(r,delta=predecessor+"-"+r["delta"].split("-")[1])
                 for r in stats if r["delta"]!=equal]==prior["paired"],
                "bootstrap reproduction")
        print(arm,"CPU check passed: 328 pairs, 656 files,",controls(arm),"verified. No inference or writes.")
        return
    audit=evaluate(manifest,rows,arm)
    summary=summarize(rows,arm)
    pairs=paired(rows,comparisons(arm))
    require(digest(path)==sha and previous.verify_sources()==cfg and verify_controls(arm,cfg)[1]==locks,
            "changed checkpoint or references")
    out.mkdir(parents=True,exist_ok=True)
    for name,records in (("per_image",rows),("summary",summary),("paired",pairs)):
        output=out/f"test_{name}.csv"
        write_rows(output,records)
        audit[name+"_sha"]=digest(output)
    audit.update(locks,reference_sha256=LOCK,seconds=time.monotonic()-start,passed=True)
    result=dict(n=N,step=500,scale=4,counts=SIZE,summary=summary,paired=pairs,audit=audit,
                hashes={arm:sha,**prior["hashes"]},keys={arm:"params",**prior["keys"]},
                params=309213,precision=cfg["precision"],ensemble=False,metric=cfg["metric"],
                split=cfg["split"],device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                bootstrap=dict(seed=SEED,reps=REPS,confidence=.95,unit="image",stratified=True,
                               method="paired percentile, fixed dataset counts, equal weight per image"))
    atomic_json(out/"test.json",result)
    for p in pairs:
        if p["dataset"]=="all_328":
            print(p,flush=True)


if __name__=="__main__":
    main()
