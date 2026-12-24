"""Frozen SST-XL+ feature, context and gradient checks with no optimization."""
import argparse
import hashlib
import json
from statistics import median
from train_x4_jepa_s import (torch,F,np,cv2,sst,SEED,AUX,OUT,JDIR,MAN,STEPS,BATCH,
    require,tr,build_head,network,replay_masks,discrepancy,encode,masked,frequency,
    cust_windows,read_csv,write_rows,atomic_json,digest)
from x4_jepa_gh_grad import TrainReplay,BATCHES
from x4_jepa_j_context import paired_errors
from x4_cust_dino import tensor

def grad_snapshot(net,head,x,y,m,target,*,weight=AUX):
    params=tuple(net.parameters())
    def gradient(loss):
        grads=torch.autograd.grad(loss,params,allow_unused=True)
        return torch.cat([(v if v is not None else torch.zeros_like(p)).flatten()
                          for p,v in zip(params,grads)]).double()
    sr=net(x)
    primary=F.l1_loss(sr,y)+frequency(sr,y)
    aux=discrepancy(head(encode(net,masked(x,m)),m),target,m)
    g=gradient(primary)
    u=gradient(weight*aux)
    total=g+u
    vals=dict(primary=primary.detach(),aux=aux.detach(),recon_norm=g.norm(),aux_norm=u.norm(),ratio=u.norm()/g.norm(),
              cos_aux=g.dot(u)/(g.norm()*u.norm()),cos_total=g.dot(total)/(g.norm()*total.norm()))
    values=torch.stack(list(vals.values())).tolist()
    require(np.isfinite(values).all() and vals['aux_norm']>0,'invalid gradient')
    return dict(zip(vals,values))


def gradients(net,head,teacher,state,arm,root,weight):
    analysis=root/'analysis'
    sampler=torch.Generator(device='cuda').manual_seed(SEED)
    data=TrainReplay(read_csv(MAN/'train_x4.csv'))
    masks=replay_masks()
    batches=[]
    nmatch=0
    for i in range(BATCHES):
        x,y,_=data.sample(sampler)
        recorded=state['details'][i]
        require(hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()==recorded['x_sha'],'wrong training crop')
        t=sst.target(teacher,x)
        nmatch+=int(hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()==recorded['target_sha'])
        batches.append((x,y,masks[i],t))
    require(torch.equal(sampler.get_state(),data.expected_state),'random generator')
    print('SST target bitwise matches',nmatch,BATCHES,flush=True)
    rows=[]
    med={}
    ref=read_csv(root/'loss.csv')[0]
    for step in (0,STEPS):
        if step:
            net.load_state_dict(state['net'][arm],strict=True)
            head.load_state_dict(state['head'][arm],strict=True)
        for i,args in enumerate(batches,1):
            stats=grad_snapshot(net,head,*args,weight=weight)
            if i==1 and step==0:
                require(abs(stats['aux']-float(ref[arm+'_aux']))<1e-5,'initial auxiliary objective')
                require(abs(stats['primary']-float(ref[arm])-float(ref[arm+'_fft']))<1e-6,'initial reconstruction')
            rows.append(dict(step=step,batch=i,**stats))
        med[str(step)]={k:median(r[k] for r in rows[-BATCHES:]) for k in stats}
        print('Gradients',step,med[str(step)],flush=True)
    write_rows(analysis/'grad.csv',rows)
    atomic_json(analysis/'grad.json',dict(median=med,batches=BATCHES,crops=BATCHES*BATCH,
                                     exact_targets=nmatch,aux_weight=weight,checkpoint=digest(root/'last.pt')))


@torch.no_grad()
def test_context(student,head,teacher,arm,root):
    analysis=root/'analysis'
    original=network()
    student.eval()
    head.eval()
    valid=read_csv(MAN/'valid_x4.csv')
    old=read_csv(JDIR/'analysis'/'context.csv')
    require([r['id'] for r in valid]==[r['id'] for r in old] and len(valid)==100,'context IDs')
    rows=[]
    for start in range(0,len(valid),BATCH):
        xx=[];yy=[]
        for row in valid[start:start+BATCH]:
            low,high=tr.get_pair(row,False)
            a,b=[(n-64)//2 for n in low.shape[:2]]
            xx.append(tensor(low[a:a+64,b:b+64]))
            yy.append(tensor(high[4*a:4*a+256,4*b:4*b+256]))
        x=torch.cat(xx)/255.
        y=torch.cat(yy)
        selection=old[start:start+BATCH]
        masks=torch.zeros(BATCH,16,16,dtype=torch.bool,device='cuda')
        center=torch.zeros_like(masks)
        center[:,4:12,4:12]=True
        for i,r in enumerate(selection):
            a,b=int(r['meda_row']),int(r['meda_col'])
            masks[i,a:a+8,b:b+8]=True
            require(r['donor_id']==selection[i-1]['id'],'wrong donor')
        feat=sst.feature(teacher,x)
        t=sst.normalize(feat)
        rgb=teacher.upsampler(feat,x)
        if start==0:
            # The supervised tensor is exactly the tensor consumed by SST's full decoder.
            captured=[]
            hook=teacher.upsampler.register_forward_pre_hook(lambda _,args:captured.append(args[0]))
            try:full=teacher(x)
            finally:hook.remove()
            require(torch.equal(full,rgb) and torch.equal(captured[0],feat),'feature tap')
        errors={key:paired_errors(student,head,x,m,t).cpu().numpy() for key,m in [('center',center),('meda',masks)]}
        outputs={'teacher':rgb,'EMA':original(x),arm:student(x)}
        out={k:q.clamp(0,1).mul(255.).round() for k,q in outputs.items()}
        for i,r in enumerate(selection):
            item=dict(id=r['id'],donor_id=r['donor_id'])
            for name,e in errors.items():
                item[name+'_matched'],item[name+'_swapped']=map(float,e[i])
            for name,q in out.items():
                item[name+'_psnr']=float(tr.metrics(y[i:i+1],q[i:i+1])[0])
            rows.append(item)
        if len(rows)%20==0:print('Context',len(rows),flush=True)
    idx=np.random.default_rng(SEED).integers(0,25,(20000,25))
    result=dict(n=100,crop=64,teacher_sha=sst.SHA,decoder_input_verified=True,student_step=STEPS)
    for name in ('center','meda'):
        a,b=np.array([[r[name+'_matched'],r[name+'_swapped']] for r in rows]).T
        d=b-a
        lo,hi=np.quantile(d.reshape(25,4).mean(1)[idx].mean(1),[.025,.975])
        result[name]=dict(matched=float(a.mean()),swapped=float(b.mean()),delta=float(d.mean()),
                          wins=int((d>0).sum()),low=float(lo),high=float(hi))
    result['crop_psnr']={k:float(np.mean([r[k+'_psnr'] for r in rows])) for k in outputs}
    write_rows(analysis/'context.csv',rows)
    atomic_json(analysis/'context.json',result)
    print(result,flush=True)


def main(arm='S'):
    multipliers={'S':1,'T':10,'T2':20,'T3':40}
    require(arm in multipliers,'unknown experiment')
    root=OUT.parent/('jepa_'+arm.lower())
    weight=json.loads((root/'config.json').read_text(encoding='utf8'))['aux_weight']
    require(weight==AUX*multipliers[arm],'wrong auxiliary weight')
    tr.BATCH=BATCH
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(SEED)
    cust_windows.install()
    (root/'analysis').mkdir(exist_ok=True,parents=True)
    state=torch.load(root/'last.pt',map_location='cpu',weights_only=True)
    require(state['step']==STEPS,'expected final checkpoint')
    net=network().requires_grad_(True).train()
    head=build_head()
    teacher=sst.load_teacher()
    gradients(net,head,teacher,state,arm,root,weight)
    test_context(net,head,teacher,arm,root)
    require(all(p.grad is None for p in teacher.parameters()),'teacher changed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',choices=('S','T','T2','T3'),default='S')
    main(parser.parse_args().arm)
