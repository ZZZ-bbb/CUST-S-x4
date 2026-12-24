"""Controlled T2 / T3 runs. Start T3 only on a verified positive DIV2K result."""
import argparse
import json
import train_x4_jepa_s as base
import train_x4_jepa_t as prior
from train_x4_jepa_s import (RUN, STEPS, SEED, require, read_csv, digest, torch,
                             np, atomic_json)

WEIGHTS={'T':0.005, 'T2':0.01, 'T3':0.02}

def root(arm):
    return RUN/('jepa_'+arm.lower())

def load(path):
    return json.loads(path.read_text(encoding='utf8'))

def gate():
    """Primary outcome at the fixed endpoint. No external benchmark inputs."""
    r=root('T2')
    status=load(r/'status.json')
    check=load(r/'check.json')
    require(status['stage']=='complete' and status['step']==STEPS==500,'T2 not complete')
    require(check['same_sampling_as_T'] and check['frozen_teacher'] and check['matched_batches']==20,
            'incomplete T2 controls')
    require(load(r/'config.json')==dict(load(root('T')/'config.json'),aux_weight=0.01),'T2 settings')
    a,b=[read_csv(root(k)/'valid_000500.csv') for k in ('T2','T')]
    require([v['id'] for v in a]==[v['id'] for v in b]==[str(i).zfill(4) for i in range(801,901)],
            'validation image IDs')
    d=np.array([float(x['T2_psnr'])-float(y['T_psnr']) for x,y in zip(a,b,strict=True)])
    idx=np.random.default_rng(SEED).integers(0,len(d),(20000,len(d)))
    mean=float(d.mean())
    lo,hi=map(float,np.quantile(d[idx].mean(1),[.025,.975]))
    last=status['valid'][-1]
    require(last['step']==500 and all(abs(last['T2'][k]-v)<1e-12 for k,v in
            [('delta',mean),('low',lo),('high',hi)]),'gate calculation mismatch')
    return dict(metric='DIV2K validation Y-PSNR, T2 minus T',step=500,n=len(d),seed=SEED,
                bootstrap=20000,confidence=0.95,mean=mean,low=lo,high=hi,
                wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),
                decision_rule='mean > 0 and low > 0',continue_T3=mean>0 and lo>0,
                validation_hashes={k:digest(root(k)/'valid_000500.csv') for k in ('T2','T')},
                models={k:digest(root(k)/(k+'_000500.pt')) for k in ('T2','T')})

class Trial(prior.Trial):
    def __init__(self):
        super().__init__()
        self.controls=['T2','T'] if self.arm=='T3' else ['T']
        self.fields=tuple(self.arm+k for k in ('','_aux','_fft','_share'))
        self.comparisons=tuple((k,self.arm+('' if i==0 else k))
                               for i,k in enumerate(self.controls+['S','J','G','EMA']))

    def references(self,step,valid):
        ref=prior.Trial.references(step,valid)
        for k in self.controls:
            rows=read_csv(root(k)/f'valid_{step:06d}.csv')
            require([r['id'] for r in rows]==[r['id'] for r in valid],k+' validation IDs')
            ref[k]=np.array([[float(r[k+'_psnr']),float(r[k+'_ssim'])] for r in rows])
        return ref

    def check_config(self):
        cfg=load(root('T')/'config.json')
        require(cfg['aux_weight']==WEIGHTS['T'] and self.cfg==dict(cfg,aux_weight=WEIGHTS[self.arm]),
                'only auxiliary weight may change')
        for arm in self.controls:
            check=load(root(arm)/'analysis'/'audit.json')
            require(check['passed'] and digest(root(arm)/(arm+'_000500.pt'))==check['export_sha256'][arm],
                    'reference model '+arm)
        print(self.arm,'matched T except for auxiliary coefficient',self.aux_weight,flush=True)

    def check_replay(self):
        flags=dict(matched_batches=20,aux_weight=self.aux_weight)
        for k in ['S',*self.controls]:
            state=torch.load(root(k)/'last.pt',map_location='cpu',weights_only=True)
            require(state['step']==500 and torch.equal(self.g.get_state(),state['g']),k+' crop RNG')
            require(len(self.details)==20 and self.details==state['details'],k+' crops and targets')
            for suffix in ('','_aux','_fft','_share'):
                require(abs(self.loss[0][self.arm+suffix]-state['loss'][0][k+suffix])<1e-6,'initial losses')
            flags['same_sampling_as_'+k]=True
        return flags

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',choices=('T2','T3'),default='T2')
    parser.add_argument('--gate-only',action='store_true')
    args=parser.parse_args()
    if args.gate_only or args.arm=='T3':
        result=gate()
        atomic_json(root('T2')/'gate.json',result)
        print(result)
        if args.gate_only or not result['continue_T3']:
            return
    Trial.arm=args.arm
    Trial.out=root(args.arm)
    Trial.public=base.PUBLIC.with_name(Trial.out.name+'.json')
    Trial.aux_weight=WEIGHTS[args.arm]
    base.main(Trial)
    if args.arm=='T2' and load(Trial.out/'status.json')['stage']=='complete':
        result=gate()
        atomic_json(Trial.out/'gate.json',result)
        print(result)

if __name__=='__main__':main()
