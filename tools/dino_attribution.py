"""Attribute linear expert selection errors on held-out crops using the first seed."""
import numpy as np
from dino_probe import OUT, TRAIN, G, N, VMASK, SEEDS, write


def main():
    d = np.load(OUT/"blocks.npz")
    tile = N*4//G
    count = VMASK.reshape(G,tile,G,tile).sum((1,3)).ravel()
    rows = []
    for method in ("DINOv2","texture","joint"):
        for i,base in enumerate(d["base"]):
            error = d[method+"_all"][i]
            assigned = d[method+"_ids"][i]
            best = error.argmin(-1)
            actual = error[np.arange(len(assigned)),assigned]
            np.testing.assert_allclose(actual,d[method+"_sse"][i])
            for p,j in enumerate(assigned):
                row,col = divmod(p,G)
                err,ref = actual[p],error[p,best[p]]
                rows.append(dict(method=method,seed=SEEDS[0],source_id=f"{TRAIN+1+i:04d}",
                                 grid_row=row+1,grid_col=col+1,lr_left=14*col,lr_top=14*row,
                                 assigned=f"E{j+1}",best_posthoc=f"E{best[p]+1}",
                                 base_db=round(-10*np.log10(base[p]/count[p]),6),
                                 routed_db=round(-10*np.log10(err/count[p]),6),
                                 gain_db=round(10*np.log10(base[p]/err),6),
                                 switch_gain_db=round(10*np.log10(err/ref),6),
                                 saved_sse=base[p]-err,switchable_sse=err-ref,remaining_sse=ref))
    write("block_attribution.csv",rows)
    print(len(rows),"block records")


if __name__=="__main__":
    main()
