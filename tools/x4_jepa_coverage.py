"""Read-only replay of the region sampler. Counts refer to positions within a crop."""
import json
from train_x4_jepa import OUT, SEED, BATCH, STEPS, torch, np, require, masks, write_rows, atomic_json

def main():
    config=json.loads((OUT/'config.json').read_text(encoding='utf8'))
    with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,type(np.dtype('float64'))]):
        last=torch.load(OUT/'last.pt',map_location='cpu',weights_only=True)
    require((config['seed'],config['batch'],config['steps'],last['step'])==(SEED,BATCH,STEPS,STEPS),
            'sampler configuration changed')
    g=torch.Generator(device='cuda').manual_seed(SEED+1)
    draws=torch.cat([masks(BATCH,g) for _ in range(STEPS)]).cpu()
    require(torch.equal(last['mg'],g.get_state()),'mask generator state does not match checkpoint')
    require(draws.shape==(BATCH*STEPS,16,16) and (draws.sum((1,2))==64).all(),'invalid target size')
    counts=draws.sum(0).numpy()
    n=len(draws)
    placements=np.zeros((16,16),dtype=np.int64)
    for y in range(9):
        for x in range(9):
            placements[y:y+8,x:x+8]+=1
    # Sum-normalized per-location weights. Visible and masked errors are separately averaged.
    p=counts/n
    old=p/64
    dense=(p/64+.5*(1-p)/192)/1.5
    equal=np.full_like(p,1/256)
    signals={'masked_only':old,'masked_plus_half_visible':dense,'uniform_all':equal}
    def report(x):
        require(np.isclose(x.sum(),1),'expected weights sum to 1')
        center=float(x[7:9,7:9].mean())
        corners=float(x[::15,::15].mean())
        return dict(center_mean=center,corners_mean=corners,ratio=center/corners)
    rows=[dict(y=i,x=j,selected=int(counts[i,j]),expected_probability=placements[i,j]/81,
               **{k:v[i,j] for k,v in signals.items()}) for i in range(16) for j in range(16)]
    results=dict(crops=n,step=STEPS,rng_state_verified=True,expected_center=int(placements[7,7]),
                 expected_corner=int(placements[0,0]),origins=81,center=counts[7:9,7:9].tolist(),
                 corners=counts[::15,::15].tolist(),relative_weight={k:report(v)['ratio'] for k,v in signals.items()})
    write_rows(OUT/'analysis'/'coverage.csv',rows)
    atomic_json(OUT/'analysis'/'coverage.json',results)
    web=OUT.parents[2]/'dashboard'/'dist'/'samples'
    if web.is_dir():
        atomic_json(web/'coverage.json',dict(results,grid=counts.tolist()))
    print(results)
if __name__=='__main__':main()
