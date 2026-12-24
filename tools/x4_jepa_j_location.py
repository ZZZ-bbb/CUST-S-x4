"""Separate position preference from content on 100 pre-existing center crops."""
from train_x4_jepa_j import (torch,F,tr,cv2,np,network,OUT,read_csv,write_rows,atomic_json,require,
                             guided_forward,diagnostic,SEED)
from x4_cust_dino import tensor

AN=OUT/'analysis'


def spatial(index):
    edge=np.isin(index//9,[0,8])
    side=np.isin(index%9,[0,8])
    return dict(edge=float((edge|side).mean()),corner=float((edge&side).mean()),
                counts=np.bincount(index,minlength=81).reshape(9,9).tolist())


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    logs=read_csv(OUT/'windows.csv')
    require(len(logs)==2000,'missing train crop')
    v={k:np.array([float(row[k]) for row in logs]) for k in logs[0]}
    train={k:dict(**spatial(v[k].astype(int)),share=float(v[k+'_share'].mean())) for k in ('random','guided')}
    train.update(n=len(logs),wins=int((v['guided_share']>v['random_share']).sum()),
                 ties=int((v['guided_share']==v['random_share']).sum()))
    net=network()
    _,valid=tr.get_rows(False)
    context=read_csv(AN/'context.csv')
    require([r['id'] for r in valid]==[r['id'] for r in context],'validation order')
    all_scores=[]
    masks=[]
    for i in range(0,len(valid),4):
        xx=[];yy=[]
        for row in valid[i:i+4]:
            low,high=tr.get_pair(row,False)
            a,b=[(m-64)//2 for m in low.shape[:2]]
            xx.append(tensor(low[a:a+64,b:b+64]))
            yy.append(tensor(high[4*a:4*a+256,4*b:4*b+256]))
        x=torch.cat(xx)/255.
        y=torch.cat(yy)/255.
        pred,m,score=guided_forward(net,x)
        _,mse=diagnostic(pred,y,m)
        total=mse.sum((1,2))[:,None]
        require((total>0).all(),'zero error')
        coverage=64*F.avg_pool2d(mse[:,None],8,1).flatten(1)/total
        all_scores.append(coverage)
        masks.append(score.argmax(1))
    positions=torch.cat(masks).cpu().numpy()
    require(np.array_equal(positions,[9*int(r['meda_row'])+int(r['meda_col']) for r in context]),'fixed EMA positions')
    data=torch.cat(all_scores).cpu().double().numpy()
    require(data.shape==(100,81) and np.isfinite(data).all(),'coverage matrix')
    # For every recipient average over the 99 donor images' actual selected positions.
    # This preserves the position histogram exactly; it changes only image-position pairing.
    matched=data[np.arange(len(data)),positions]
    shuffled=(data[:,positions].sum(1)-matched)/(len(data)-1)
    uniform=data.mean(1)
    change=matched-shuffled
    rng=np.random.default_rng(SEED)
    # An independent label-permutation test of image-position association.
    perms=np.stack([rng.permutation(positions) for _ in range(10000)])
    null=data[np.arange(len(data)),perms].mean(1)
    result=dict(n=len(data),**spatial(positions),matched=float(matched.mean()),shuffled=float(shuffled.mean()),
                uniform=float(uniform.mean()),delta=float(change.mean()),wins=int((change>0).sum()),
                permutation_p=float((1+(null>=matched.mean()).sum())/(1+len(null))),permutations=len(null),seed=SEED)
    rows=[dict(id=r['id'],position=int(p),matched=a,shuffled=b,uniform=c)
          for r,p,a,b,c in zip(valid,positions,matched,shuffled,uniform)]
    write_rows(AN/'position.csv',rows)
    atomic_json(AN/'position.json',dict(train=train,validation=result))
    print({k:v for k,v in result.items() if k!='counts'})

if __name__=='__main__':main()
