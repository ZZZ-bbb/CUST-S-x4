"""Recheck the distributed ZIP on the first x4 case from each benchmark, in isolation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from train_x4 import ROOT, atomic_json, digest, read_csv
from x4_benchmark import SIZE, check_manifest, decode, load_images, scores
from x4_compact import OUT


def replay():
    archive = OUT / 'CUST-296K-x4.zip'
    audit = json.loads((OUT / 'CUST-296K-x4_audit.json').read_text(encoding='utf8'))
    test = json.loads((OUT / 'locked_test/verified.json').read_text(encoding='utf8'))
    assert digest(archive) == audit['zip_sha']
    assert test['config']['model_sha'] == audit['files']['compact_x4.pt']
    rows = check_manifest()
    table = OUT / 'locked_test/per_image.csv'
    assert digest(table) == test['audit']['score_file_sha']
    lookup = {(r['dataset'],r['id']):r for r in read_csv(table)}
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    cases = []
    with tempfile.TemporaryDirectory(dir=OUT) as d, zipfile.ZipFile(archive) as z:
        folder = Path(d)
        for filename, sha in audit['files'].items():
            assert Path(filename).name == filename
            dest = folder / filename
            dest.write_bytes(z.read(archive.stem + '/' + filename))
            assert digest(dest) == sha
        for name in SIZE:
            row = next(r for r in rows if r['dataset'] == name)
            gt = load_images(row)[1]
            src = ROOT / row['lr']
            filename = name + '.png'
            subprocess.run([sys.executable,'-B','compact_sr.py',str(src),filename,'--device','cuda'],
                           cwd=folder,env=env,check=True)
            img = decode((folder/filename).read_bytes())
            assert img.shape == gt.shape
            p,s = scores(gt,img,4)
            ref = lookup[name, row['id']]
            dp,ds = abs(p-float(ref['psnr'])), abs(s-float(ref['ssim']))
            cases.append(dict(dataset=name,id=row['id'],png_sha=digest(folder/filename),shape=list(img.shape),
                              psnr=p,ssim=s,psnr_abs=dp,ssim_abs=ds))
            print(name,row['id'],dp,ds,flush=True)
            assert dp < 1e-4 and ds < 1e-5
    atomic_json(OUT/'package_replay.json',dict(zip_sha=audit['zip_sha'],model_sha=test['config']['model_sha'],
                device=test['config']['device'],selection='first image in the manifest of each dataset',cases=cases))


if __name__=='__main__':
    replay()
