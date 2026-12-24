"""Build CUST-S from the deployment spec on CPU with no data or saved parameters."""
import json
from pathlib import Path
import torch
from x4_sub200 import check
from x4_sub200_hybrid import build

@torch.inference_mode()
def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    path = Path(__file__).resolve().parents[1]/'runs/x4/sub200/selection/sfreeze.json'
    record = json.loads(path.read_text(encoding='utf-8'))
    net = build(record['spec']).eval()
    size = check(net)
    if size!=record['parameters'] or size!=198873:
        raise ValueError('Deployment parameter count')
    print('CUST-S, CPU, untrained weights, shape test only')
    print('Blocks',len(net.core.feats),'parameters',size,'FP32 bytes',4*size)
    for h,w in [(48,48),(55,73)]:
        y = net(torch.rand(1,3,h,w))
        if y.shape!=(1,3,h*4,w*4) or not torch.isfinite(y).all():
            raise ValueError('Unexpected x4 output')
        print((h,w),'->',tuple(y.shape[-2:]))

if __name__=='__main__':
    main()
