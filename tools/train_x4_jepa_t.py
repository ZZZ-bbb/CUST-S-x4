"""T: matched frozen SST-XL+ arm, tenfold masked prediction coefficient."""
import json
import train_x4_jepa_s as base
from train_x4_jepa_s import RUN, require, read_csv, digest, torch, np, STEPS

OUT=RUN/'jepa_t'
PUBLIC=base.PUBLIC.with_name('jepa_t.json')
AUX=0.005
FIELDS=('T','T_aux','T_fft','T_share')


class Trial(base.Trial):
    arm='T'
    aux_weight=AUX
    out=OUT
    public=PUBLIC
    fields=FIELDS
    comparisons=(('S','T'),('J','TJ'),('G','TG'),('EMA','TEMA'))

    @staticmethod
    def references(step,valid):
        ref=base.refs(step,valid)
        rows=read_csv(base.OUT/f'valid_{step:06d}.csv')
        require([r['id'] for r in rows]==[r['id'] for r in valid],'S validation IDs')
        ref['S']=np.array([[float(r['S_psnr']),float(r['S_ssim'])] for r in rows])
        return ref

    def check_config(self):
        prev=json.loads((base.OUT/'config.json').read_text(encoding='utf8'))
        require(prev['aux_weight']==0.0005 and self.cfg==dict(prev,aux_weight=10*prev['aux_weight']),
                'expected only a tenfold change to auxiliary loss')
        audit=json.loads((base.OUT/'analysis'/'audit.json').read_text(encoding='utf8'))
        require(audit['passed'] and audit['export_sha256']['S']==digest(base.OUT/'S_000500.pt'),
                'S reference model')
        print('T matched S. Only auxiliary coefficient changes:',prev['aux_weight'],'->',AUX,flush=True)

    def check_replay(self):
        prior=torch.load(base.OUT/'last.pt',map_location='cpu',weights_only=True)
        require(prior['step']==STEPS and torch.equal(self.g.get_state(),prior['g']),'S sampling changed')
        require(len(self.details)==20 and self.details==prior['details'],'S inputs or targets changed')
        for name in FIELDS:
            require(abs(self.loss[0][name]-prior['loss'][0]['S'+name[1:]])<1e-6,'S initial values')
        return dict(same_sampling_as_S=True,matched_batches=len(self.details),aux_weight=AUX)

if __name__=='__main__':
    base.main(Trial)
