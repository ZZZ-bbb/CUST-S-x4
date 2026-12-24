"""One RGB image, one bilinear CUST forward. No network access or reference image."""
import argparse
from pathlib import Path
import torch
from x4_compact_fast import load_deploy
from x4_compact import restore

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',help='Low-resolution image')
    parser.add_argument('dest',help='New output PNG path')
    parser.add_argument('--model',default=Path(__file__).with_name('compact_x4.pt'))
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    a=parser.parse_args()
    with torch.inference_mode():
        restore(a.model,a.source,a.dest,a.device,loader=load_deploy)
    print('Wrote',a.dest)
