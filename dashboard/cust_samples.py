"""Export the five pre-selected example crops for the frozen CUST head study."""
from sample_results import scenes, save_crop, publish, verify_psnr, require, read_csv
import x4_cust_dino as cust
import torch

@torch.inference_mode()
def main():
    cust.setup_cuda()
    records={(r['mode'],r["id"]):r for r in read_csv(cust.OUT/"per_image.csv")}
    net=cust.network()
    heads=cust.load_heads()
    updates=[]
    for row,_,x,y,lr,_,ref_y,_ in scenes():
        sr,feat=cust.predict(net,cust.tensor(lr)/255.)
        code=row["id"]
        entry=dict(id=code)
        for mode in ("frozen","joint12","v3joint12","texture12"):
            mask=cust.route(row,mode) if mode in cust.MODES else None
            pred=cust.calibrate(sr,feat,heads,mode,mask).clamp(0,1).mul(255).round()
            rgb=pred.byte()[0].permute(1,2,0).cpu().numpy()
            key="cust_"+mode
            entry[key+"_psnr"]=verify_psnr(ref_y,rgb,records[mode,code])
            entry[key]=save_crop(code+"_"+key,rgb,x,y)
        updates.append(entry)
        del sr,feat
        print(code,"validated",flush=True)
    require(len(updates)==5,"scenes")
    publish(updates)
if __name__=="__main__":main()
