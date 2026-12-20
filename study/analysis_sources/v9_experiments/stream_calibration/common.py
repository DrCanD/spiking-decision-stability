from pathlib import Path
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[v]='1'
import hashlib,json,time,sys, numpy as np,torch
import torch.nn.functional as F
torch.set_num_threads(1)
torch.set_grad_enabled(False)
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent
D=H.parents[1]/'03_Deneyler'
D11=D/'D11B_Yuksek_Dogruluk'
D25=D/'D25'
VAL=H.parents[1]/'inputs'/'validation'
sys.path.insert(0,str(D25))
from model import Net
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
FZ=json.loads((D11/'code_freeze.json').read_text(encoding='utf8'))
def check(f):
    assert digest(f)==FZ['data_files'][str(f)]
    return f
def batch(n,b=32):
    for i in range(0,n,b): yield slice(i,min(i+b,n))
def tensor(x):return torch.as_tensor(x,device='cuda',dtype=torch.float64)
def cpu(x):return x.cpu().numpy()
def report(a,name,d):
    p=d/name;p.write_text(json.dumps(a,indent=2,default=lambda x:x.item()),encoding='utf8')
def getnet(data,seed):
    name=f'{data}_{seed}'+('_full' if data=='SSC' else '')
    c=D25/name
    meta=json.loads((c/'forward.json').read_text())
    ck=D11/'agirliklar'/meta['checkpoint']
    assert digest(ck)==meta['ck_sha']==FZ['weights'][ck.name]
    raw=torch.load(ck,weights_only=True,map_location='cpu')
    net=Net(raw['state'],meta['L'],meta['beta'],meta['zb'],'cuda')
    return net,meta,c
def testdata(data,root,sub=False):
    ref=np.load(root/'readout.npz')
    cert=np.load(root/'phase.npz')
    src=np.load(check(D11/(data.lower()+'_kisi_kayitlari.npz')))
    assert np.array_equal(src['test_speaker'],ref['speaker']) 
    assert np.array_equal(ref['ids'],cert['ids']) and np.array_equal(ref['ids'],np.arange(len(ref['ids'])))
    assert np.array_equal(ref['mf'].argmax(1),cert['winner'])
    assert not cert['uncertain'].any() and np.array_equal(cert['sharp'],~cert['adverse'])
    ids=np.flatnonzero(ref['held'])
    if data=='SSC' and sub:
        pi=np.load(D25/root.name.removesuffix('_full')/'readout.npz')['ids']
        rng=np.random.default_rng(93531)
        sp=ref['speaker']
        ids=np.sort(np.concatenate([rng.choice(np.flatnonzero(sp==i),size=min(2,np.sum(sp==i)),replace=False) for i in np.unique(sp)]))
    out={k:ref[k][ids] for k in ('ids','speaker','labels','mf','rounded')}
    out['sharp']=cert['sharp'][ids]
    assert len(np.intersect1d(src['cal_speaker'],out['speaker']))==0
    assert len(np.unique(out['speaker']))==(2 if data=='SHD' else 498)
    return out

def op(x,block):
    W,bias,K,mu,scale,offset=block
    m=F.linear(x,W,bias)
    y=torch.bmm(K,m.permute(2,1,0).contiguous())
    return ((y.permute(2,1,0).contiguous()-mu)*scale+offset).sigmoid()

def spike(prefix,phase=.5):
    val=prefix+phase
    counts=val.floor()
    z=torch.diff(counts,dim=1,prepend=torch.zeros_like(counts[:,:1]))
    invalid=((z!=0)&(z!=1)).sum()
    return z,invalid,(val-val.round()).abs().amin()
