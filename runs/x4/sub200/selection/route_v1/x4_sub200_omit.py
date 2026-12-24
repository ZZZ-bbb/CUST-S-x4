"""Training-only sensitivity to replacing local FFNs with a fitted 3x3 residual."""
import x4_sub200_branches as diag
from x4_sub200_branches import count,nn,torch,apply,argparse

class NoChange(nn.Module):
    def forward(self,x,size):return 0.

def probe(old,x,extended=False):
    prior,scale=old.meda.ffn,old.meda.norm2
    saving=8130-count(old.mid_conv)-count(prior)-count(scale)
    try:
        old.meda.ffn=NoChange()
        old.meda.norm2=nn.Identity()
        y=apply(lambda t:old.meda(old.cust(t),old.patch_size),x)
    finally:
        old.meda.ffn,old.meda.norm2=prior,scale
    yield 'without_local_ffn',y,saving

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('model')
    p.add_argument('--fit',type=int,default=96)
    p.add_argument('--n',type=int,default=48)
    p.add_argument('--penalty',type=float,default=.002)
    p.add_argument('--threads',type=int,default=3)
    p.set_defaults(extended=False)
    diag.options=probe
    diag.run(p.parse_args())
