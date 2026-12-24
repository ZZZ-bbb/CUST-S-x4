"""Offline verification of x4 records. Does not require PyTorch, weights or image files."""
import argparse
import numpy as np
from x4_sota_data import ROOT, SIZES, SEEDS, REF, PLAN, compare, rows, read, sha, verify
from x4_sub200_seed_eval import baseline, quality, validate_rows, aggregate

def run(draft=False):
    _,_,diffs,_,summary = compare(draft)
    meta,_,reference = baseline()
    protocol = read(SEEDS/'protocol.json')['protocol']
    for name,value in protocol['training_code'].items():
        verify(sha(ROOT/'tools'/(name+'.py'))==value, 'Training code '+name)
    for name,value in protocol['recipe_sha'].items():
        verify(sha(SEEDS.parent/name/'config.json')==value, 'Recipe '+name)
    for name,value in protocol['fixed'].items():
        if not name.endswith('.pt'):
            verify(sha(SEEDS.parent/name)==value, 'Source '+name)
    results = []
    vectors = []
    for seed in summary['completed']:
        folder = SEEDS/f's{seed}'
        freeze = read(folder/'freeze.json')['record']
        lock = read(folder/'eval/selection.json')
        verify(lock['manifest']==meta['manifest'] and lock['baseline_sha']==meta['csv_sha'], 'Benchmarks')
        verify(lock['protocol_sha']==freeze['protocol_sha']==sha(SEEDS/'protocol.json'), 'Protocol')
        verify(lock['params']==freeze['params']==198873 and lock['seed']==freeze['seed']==seed, 'Run')
        verify(lock['weights_sha']==freeze['weights_sha'] and lock['freeze_sha']==sha(folder/'freeze.json'), 'Freeze')
        verify(lock['mode']=='fast' and lock['dtype']=='FP32' and not lock['tf32'], 'Inference')
        for name,value in {**lock['metric_code'],**lock['model_code']}.items():
            verify(sha(ROOT/'tools'/name)==value, 'Evaluation source '+name)
        for phase,value in freeze['config'].items():
            verify(sha(folder/phase/'config.json')==value,'Stage '+phase)
        for phase,n in protocol['updates'].items():
            stage = folder/phase
            status = read(stage/'status.json')
            verify(status['stage']=='complete' and status['step']==n, (seed,phase))
            log = rows(stage/'loss.csv')
            verify([int(r['step']) for r in log]==[1,*range(100,n+1,100)],'Step log')
            verify(np.isfinite([float(r['loss']) for r in log]).all(), 'Loss')
            verify(read(stage/'valid.json')[-1]['sha']==lock['stages'][phase]['sha'],'Validation')
        records = rows(folder/'test.csv')
        validate_rows(records, reference)
        vectors.append([float(r['loss']) for r in records])
        result = dict(**lock, lock_sha=sha(folder/'eval/selection.json'), csv_sha=sha(folder/'test.csv'), **quality(records))
        verify(read(folder/'result.json')==result, 'Scoring')
        results.append(result)
    verify(len({r['tensor_sha'] for r in results})==len(results), 'Duplicate weight fingerprints')
    verify(results==summary['runs'] and aggregate(results)==summary['stats'], 'Statistics')
    if not draft:
        audit = read(SEEDS/'audit.json')
        stability = rows(SEEDS/'image_stability.csv')
        verify(sha(SEEDS/'image_stability.csv')==audit['csv_sha'] and len(stability)==328,'Stability')
        for r,v,ref in zip(stability,np.asarray(vectors).T,reference):
            verify((r['dataset'],r['id'])==(ref['dataset'],ref['id']),'Order')
            verify(np.array_equal(v,[float(r[f'loss_s{k}']) for k in PLAN]), 'Image loss')
            verify(int(r['n_loss_ge_0.15'])==(v>=.15).sum(), 'Count')
            verify(np.isclose(float(r['mean_dB']),v.mean(),rtol=0,atol=1e-12),'Image mean')
        failures = sorted([r for r in stability if int(r['n_loss_ge_0.15'])==5],key=lambda r:-float(r['mean_dB']))
        verify(rows(SEEDS/'persistent_losses.csv')==failures and len(failures)==audit['persistent_losses'],'Failures')
    print('Verified archived metrics for',len(results),'runs,',len(SIZES),'datasets,',len(reference),'images')
    print('Mean loss and sample SD (dB)',diffs[:,-1].mean(),diffs[:,-1].std(ddof=1))
    print('Checkpoint bytes and crop caches require a separate full local audit.')

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draft',action='store_true',help='QA during training')
    run(parser.parse_args().draft)
