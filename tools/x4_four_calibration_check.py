"""Full DIV2K validation for the ridge estimate selected on training patches only."""
import torch
from x4_four import load_four,from_eight,export
from x4_four_eval import teacher
from x4_four_eval import ROOT,read,pairs,setup,validate,tr,SHA

@torch.inference_mode()
def run():
    setup()
    folder=ROOT/'ridge'
    screen=read(folder/'screen.json')
    assert len(screen['trials'])==6
    choice=max(screen['trials'],key=lambda r:r['psnr'])
    assert choice['name']==screen['best']
    dataset=read(folder/'calibration.json')
    assert dataset['teacher']==SHA
    assert len(set(r[1] for r in dataset['positions']))==len(dataset['fit'])+len(dataset['check'])
    assert torch.cuda.mem_get_info()[0]>3.5*2**30
    valid,images=pairs()
    weights=folder/(choice['name']+'.pt')
    assert tr.digest(weights)==choice['sha']
    model=load_four(weights,'cuda')
    record=validate(model,valid,images,folder,choice['name'])
    result=dict(record,sha=choice['sha'],keep=choice['keep'],target=choice['points'],step=0,arm='ridge')
    tr.atomic_json(folder/'valid.json',[result])
    print('gain over direct',record['psnr']-read(ROOT/'prune/valid.json')[-1]['psnr'],flush=True)
    parent=teacher('cpu')
    init=from_eight(parent,choice['keep']).cuda()
    tag='matched_cut_'+''.join(map(str,choice['keep']))
    path=folder/(tag+'.pt')
    export(init,path,source_sha=SHA,keep=choice['keep'])
    before=validate(init,valid,images,folder,tag)
    changed=[k for k,v in model.state_dict().items() if not torch.equal(v,init.state_dict()[k])]
    assert changed and all('.mid_conv.' in k for k in changed)
    from x4_four_review import compare_csv
    effect=compare_csv(weights.with_suffix('.csv'),path.with_suffix('.csv'),'ridge','same_layers_no_fit')
    tr.atomic_json(folder/'matched.json',dict(before=before,after=result,change=effect,changed=changed,matched_sha=tr.digest(path)))
    print('same layers, fitted - direct',effect,flush=True)

if __name__=='__main__':run()
