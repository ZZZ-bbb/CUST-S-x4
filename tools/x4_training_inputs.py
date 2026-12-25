"""Verify the GitHub x4 training files and optionally rebuild image caches.

No arguments checks the distributed files only. Training is never started here.
Cache builders use separate directories so that the locked metadata stays intact.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT/'tools'
SUB = ROOT/'runs/x4/sub200'
DATA = ROOT/'datasets'
COMPACT = SUB.parent/'compact'
SST_FILE = 'SSTXLarge_Plus_DFLIP_X4.pth'
SST = DATA/'models/sst_xl_plus_x4'/SST_FILE
SST_REV = 'd52597f388fe9778dfa4252b683c2189dd5eea3d'
URL = 'https://huggingface.co/dslisleedh/SSTXLarge_Plus_DFLIP_X4/resolve/'+SST_REV+'/'+SST_FILE
# The final four fields are the data array, the metadata file, a coordinate table
# (when needed) and the command that produces a fresh unpinned copy.
CACHES = [
    (COMPACT/'div96', 'pack.npy', 'cache.json', None,
     ['x4_compact_pairs.py','build_div96','--seed','2304','--repeats','4']),
    (SUB/'bank1', 'df2k.npy', 'cache.json', 'training.csv',
     ['x4_sub200_data.py','build_bank1','--seed','25508']),
    (SUB/'mentor', 'luma.npy', 'finished.json', 'frames.csv',
     ['x4_sub200_teacher.py','build_mentor']),
    (SUB/'focus6', 'cells.npy', 'finished.json', 'frames.csv',
     ['x4_sub200_focus.py','build_focus6','--model','s2/ema_140000.pt','--mentor','mentor']),
    (SUB/'sstbank', 'luma.npy', 'finished.json', 'targets.csv',
     ['x4_sub200_secondary.py','build_sstbank','--slots','4','--batch','4']),
]

def read(p):
    return json.loads(p.read_bytes())

def check(ok, reason):
    if not ok:
        raise RuntimeError(str(reason))

def verify_file(path, expected):
    with path.open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    check(actual == expected, f'SHA-256 mismatch for {path}: {actual} vs {expected}')

def verify_files():
    hashes = (ROOT/'training/training-files.sha256').read_text(encoding='utf-8').splitlines()
    parts = [row.split('  ',1) for row in hashes]
    for expected,key in parts:
        verify_file(ROOT/key, expected)
    plan = read(SUB/'seeds/protocol.json')['protocol']
    for name,digest in plan['training_code'].items():
        verify_file(TOOLS/(name+'.py'), digest)
    for name,digest in plan['recipe_sha'].items():
        verify_file(SUB/name/'config.json',digest)
    for name,digest in plan['fixed'].items():
        verify_file(SUB/name,digest)
    verify_file(COMPACT/'compact_x4.pt',plan['parent'])
    verify_file(SUB/'head8a/decoder.pt',read(SUB/'cal8c/config.json')['decoder_sha'])
    verify_file(SUB/'s2/ema_140000.pt',read(SUB/'focus6/finished.json')['config']['pilot_sha'])
    verify_file(SUB/'b2/ema_041000.pt',read(SUB/'rt/config.json')['transition_start']['source_sha'])
    for k in plan['stages'][:-1]:
        cfg = read(SUB/k/'config.json')
        verify_file(SUB/cfg['init'],cfg['source'])
    print(f'Verified {len(parts)} training files, including {sum(p.endswith(".pt") for _,p in parts)} .pt files.')
    print('Original six-stage input chain and protocol OK. Images and generated arrays are checked separately.')

def verify_images():
    for name,n in [('train_x4',800),('valid_x4',100),('flickr2k_x4_unique',2591),('test',328)]:
        with (DATA/'manifests'/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            images = [r for r in csv.DictReader(f) if r['scale']=='4']
        check(len(images)==n,name)
        for r in images:
            for side in ['lr','hr']:
                verify_file(DATA/r[side],r[side+'_sha256'])
        print(f'{name}: verified {n} x4 pairs',flush=True)

def get_sst(download):
    expected=read(SUB/'sstbank/finished.json')['config']['source']
    if not SST.exists() and download:
        print('Downloading the pinned SST-XL+ checkpoint from the authors',flush=True)
        with tempfile.TemporaryDirectory(dir=SST.parent) as folder:
            candidate=Path(folder)/SST_FILE
            with urlopen(URL,timeout=150) as response,candidate.open('xb') as dst:
                shutil.copyfileobj(response,dst,1024**2)
            verify_file(candidate,expected)
            if not SST.exists():
                candidate.rename(SST)
    check(SST.is_file(),f'Supply {SST} or use --fetch-sst.')
    verify_file(SST,expected)
    print('SST-XL+ checkpoint OK',flush=True)

def run(args):
    print('Running',*args,flush=True)
    subprocess.run([sys.executable,'-B','-u',str(TOOLS/args[0]),*args[1:]],cwd=ROOT,check=True)

def caches(build):
    if build:
        check(not any((SUB/'seeds').glob('s[0-9]*')), 'Use the clean training ZIP in a new directory. This folder has archived or active seed runs.')
        (ROOT/'dashboard/dist/samples/sub200').mkdir(exist_ok=True,parents=True)
        if not (SUB/'sstbank/luma.npy').exists():
            get_sst(False)
    for folder,filename,metadata,table,args in CACHES:
        wanted=read(folder/metadata)
        target=folder/filename
        if table:
            tablekey={'training.csv':'locations','frames.csv':'frames','targets.csv':'table'}[table]
            verify_file(folder/table,wanted[tablekey])
        if build and not target.exists():
            run(args)
            fresh=folder.parent/args[1]
            data=fresh/filename
            verify_file(data,wanted['sha'])
            if table:
                verify_file(fresh/table,wanted[tablekey])
            else:
                check(read(fresh/metadata)['positions']==wanted['positions'],'DIV2K crops differ')
            # Keep the checked metadata, including its original time and software fields.
            # Link the verified array without overwriting a pre-existing file.
            try:
                os.link(data,target)
            except FileExistsError:
                verify_file(target,wanted['sha'])
            except OSError:
                # Some removable drives and network file systems lack hard links.
                with tempfile.TemporaryDirectory(dir=folder) as tmpdir:
                    copy=Path(tmpdir)/filename
                    shutil.copyfile(data,copy)
                    verify_file(copy,wanted['sha'])
                    if not target.exists():
                        copy.rename(target)
                    verify_file(target,wanted['sha'])
        else:
            verify_file(target,wanted['sha'])
        print('Verified',target.relative_to(ROOT),flush=True)
    if build:
        run(['x4_sub200_seeds.py','--check'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fetch-sst',action='store_true',help='Obtain the official teacher checkpoint if missing')
    opt=p.add_mutually_exclusive_group()
    opt.add_argument('--check-inputs',action='store_true',help='Also verify x4 images and all five large arrays')
    opt.add_argument('--build-caches',action='store_true',help='Check the data and rebuild missing arrays in a fresh training ZIP')
    a=p.parse_args()
    verify_files()
    if a.fetch_sst:get_sst(True)
    if a.check_inputs or a.build_caches:
        verify_images()
        caches(a.build_caches)

if __name__=='__main__':
    main()
