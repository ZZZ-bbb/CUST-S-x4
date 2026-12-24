"""Publish small, validated numeric summaries of the DINOv3 experiments."""
from pathlib import Path
import csv,json
BASE=Path(__file__).resolve().parent
OUT=BASE/"dist"/"samples"/"v3.json"
RUN=BASE.parent/"runs"/"x4"/"analysis"

def rows(p):
    if not p.is_file():return []
    with p.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))

def stats(d):
    return {k:(int if k=="wins" else float)(d["psnr_"+k]) for k in ("delta","low","high","wins")}

def main():
    result={}
    for r in rows(RUN/"dinov3"/"paired.csv"):
        if r["reference"]=="joint12" and r["step"]=="50000":
            result["joint"]=stats(r)
    grid=rows(RUN/"dinov3"/"grid_comparison.csv")
    diag=RUN.parent/"v3joint12"/"diagnosis_050000"/"metrics.json"
    if "joint" in result and grid and diag.exists():
        valid=next(r for r in grid if r["split"]=="valid")
        d=json.loads(diag.read_text(encoding="utf-8"))
        assert d["mode"]=="v3joint12" and d["n"]==100 and d["step"]==50000
        result["routing"]=dict(changed=1-float(valid["matching_fraction"]),flip_gain=d["gain_over_flipped"])
    probe=RUN/"jepa_probe"/"check.json"
    if probe.exists():
        p=json.loads(probe.read_text(encoding="utf-8"))
        assert p["optimizer_steps"]==0 and p["teacher_frozen"] and p["first_conv_grad_aux"]>0
        assert p["sr_max_abs_diff_after_removal"]==0 and p["masked_tokens"]*4==p["total_tokens"]
        result["probe"]=dict(n=len(p["ids"]),params=p["params_inference"])
    cust=RUN/"cust_dino"
    if (cust/"eval.json").exists():
        table=rows(cust/"summary.csv")
        assert len(table)==6 and all(int(r["n"])==100 for r in table)
        result["cust"]=[{k:(v if k=="mode" else float(v)) for k,v in rec.items()} for rec in table]
        for r in rows(cust/"paired.csv"):
            if r["method"]=="v3joint12" and r["reference"] in ("joint12","frozen"):
                key="cust_vs_v2" if r["reference"]=="joint12" else "cust_vs_original"
                result[key]=dict(delta=float(r["psnr_delta"]),low=float(r["psnr_lo"]),high=float(r["psnr_hi"]),wins=int(r["psnr_better"]))
        assert "cust_vs_original" in result and "cust_vs_v2" in result
    tmp=OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,allow_nan=False,indent=2),encoding="utf-8")
    tmp.replace(OUT)
    print(OUT,list(result))
if __name__=="__main__":main()
