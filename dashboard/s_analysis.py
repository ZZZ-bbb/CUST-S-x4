"""Publish verified results and frozen teacher diagnostics at fixed step 500."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PUBLIC=HERE/'dist'/'samples'
REFERENCES={'S':'J','T':'S','T2':'T','T3':'T2'}

def load(path):
    return json.loads(path.read_text(encoding='utf8'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main(arm='S'):
    reference=REFERENCES[arm]
    RUN=HERE.parent/'runs'/'x4'/('jepa_'+arm.lower())
    prior=RUN.parent/('jepa_'+reference.lower())
    AN=RUN/'analysis'
    status=load(RUN/'status.json')
    check=load(RUN/'check.json')
    audit=load(AN/'audit.json')
    replay=load(AN/'replay_000500.json')
    grad=load(AN/'grad.json')
    ctx=load(AN/'context.json')
    regions=load(AN/'regions.json')
    test=load(AN/'test.json')
    assert status==load(PUBLIC/(RUN.name+'.json')) and status['stage']=='complete' and status['step']==500
    assert check['frozen_teacher'] and check['mask_replay']==2000 and check['same_sampling_as_J']
    assert audit['passed'] and audit['all_exports_match'] and replay['passed']
    assert sha(RUN/f'{arm}_000500.pt')==regions['student_sha256']==replay['checkpoints'][arm]==audit['export_sha256'][arm]
    assert regions['n']==100 and regions['max_full_psnr_error']<1e-4 and replay['checks']==5
    assert sha(RUN/'last.pt')==grad['checkpoint'] and ctx['teacher_sha']==audit['teacher_sha256']
    assert ctx['n']==100 and ctx['decoder_input_verified'] and grad['exact_targets']==grad['batches']==20
    assert test['step']==500 and test['n']==328
    assert test['audit']['passed'] and test['hashes']['S']==audit['export_sha256']['S']
    assert test['hashes']['J']==audit['export_sha256']['J'] and test['hashes']['EMA']==audit['base_sha256']
    assert sha(AN/'test_per_image.csv')==test['audit']['per_image_sha']
    keys=['S','SG','SEMA']
    if arm!='S':
        keys=[arm+x for x in {'T':['','J','G','EMA'],'T2':['','S','J','G','EMA'],
                               'T3':['','T','S','J','G','EMA']}[arm]]
        assert test['hashes'][arm]==audit['export_sha256'][arm]
        assert test['hashes'][reference]==audit['export_sha256'][reference]
        assert audit['same_sampling_as_S'] and audit['only_config_change']=='aux_weight'
        assert audit['same_sampling_as_'+reference] and check['matched_batches']==20
        assert grad['aux_weight']==check['aux_weight']=={'T':.005,'T2':.01,'T3':.02}[arm]
        assert sha(prior/'analysis'/'regions.csv')==regions['prior_sha256']
        assert sha(prior/'analysis'/'test.json')==test['audit'][reference.lower()+'_test_sha']
    timing=check['median_cuda_ms'].copy()
    timing[reference]=load(prior/'check.json')['median_cuda_ms'][reference]
    sv=status['valid'][-1]
    pub=dict(updated=status['updated'],step=500,context=ctx,gradient=grad['median'],
             ratios=load(prior/'analysis'/'grad.json')['median'],
             timing=timing,regions=regions,changes=audit['parameter_changes'],
             test=test,paired={k:sv[k]['delta'] for k in keys})
    if arm!='S':
        comparison=load(AN/'transfer.json')
        assert comparison['n']==ctx['n'] and comparison['meda'][arm]==ctx['meda']['matched']
        assert comparison['meda'][reference]==load(prior/'analysis'/'context.json')['meda']['matched']
        assert comparison[arm+'_grad']['median']==pub['gradient']['500']['ratio']
        assert comparison[reference+'_grad']['median']==pub['ratios']['500']['ratio']
        pub['transfer']=comparison
    if arm in ('T2','T3'):
        gate=load(RUN.parent/'jepa_t2'/'gate.json')
        assert gate['models']['T2']==test['hashes']['T2'] and gate['models']['T']==test['hashes']['T']
        assert gate['continue_T3']==(gate['mean']>0 and gate['low']>0)
        if arm=='T3':assert gate['continue_T3']
        pub['gate']=gate
    path=PUBLIC/(arm.lower()+'_analysis.json')
    path.with_suffix('.tmp').write_text(json.dumps(pub,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    path.with_suffix('.tmp').replace(path)
    print('Published',arm,'diagnostics for',status['updated'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',choices=tuple(REFERENCES),default='S')
    main(parser.parse_args().arm)
