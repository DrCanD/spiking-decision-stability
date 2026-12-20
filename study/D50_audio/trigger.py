"""Fit or apply a causal trigger on locally supplied N-TIDIGITS18 data."""
from pathlib import Path
import os, sys, json, hashlib, time, csv
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import h5py

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
HERE=Path(__file__).resolve().parent
WORK=Path(os.environ.get('D50_WORK',HERE.parent/'private'))
ARCHIVE=Path(os.environ['D50_ARCHIVE'])
RAW=ARCHIVE/'work/decision/n-tidigits.hdf5'
FROZEN=ARCHIVE/'outputs/decision/audio'
SYMBOL='o123456789z'
def sha(p):
    with p.open('rb') as fi:
        return hashlib.file_digest(fi,'sha256').hexdigest()
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def dump(name,data):
    (WORK/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def table(name,rows):
    with (WORK/name).open('w',newline='',encoding='utf8') as fi:
        w=csv.DictWriter(fi,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def check():
    assert sha(HERE/'protocol.md')==read(HERE/'freeze.json')['protocol_sha256']
    assert sha(RAW)==read(FROZEN/'data.json')['raw']=='e74371fa81c8bd4192924681fb165fce147c3205f611412b498983c62f3d1fe3'
    assert sha(FROZEN/'freeze.json')=='42e727df65c9bdcac43ae29b68e37d77cf6ba4a54f353ee33a42d87b136a1839'
    assert sha(FROZEN/'data.json')==read(FROZEN/'freeze.json')['files']['outputs/decision/audio/data.json']
    assert ''.join(read(FROZEN/'data.json')['classes'])==SYMBOL
def who(k):
    a,b,c,d=k.split('-')
    assert c in 'ab' and not set(d)-set(SYMBOL)
    return a+'-'+b
def transcript(k):
    return k.split('-')[-1]
def ids(h,part):
    src='test' if part=='test' else 'train'
    names=[q.decode() for q in h[src+'_labels']]
    assert len(set(names))==len(names)
    speakers=sorted(set(map(who,names)))
    val=set(speakers[3::4])
    groups=set(speakers) if part=='test' else val if part=='valid' else set(speakers)-val
    assert groups==set(read(FROZEN/'data.json')['parts'][part]['subjects'])
    keep=sorted(k for k in names if who(k) in groups and len(transcript(k))>1)
    assert set(map(who,keep))==groups
    return keep
def events(h,src,k):
    t=np.asarray(h[src+'_timestamps'][k],dtype='float64')
    a=np.asarray(h[src+'_addresses'][k],dtype='int64')
    assert len(a)==len(t)>0 and 0<=a.min()<=a.max()<64 and 0<=t[0]<=t[-1]
    assert np.isfinite(t).all() and np.all(t[1:]>=t[:-1])
    return t,a
def frame(t,a):
    b=np.floor(t*50).astype('int64')
    return np.log1p(np.bincount(b*64+a,minlength=(b[-1]+1)*64).reshape(-1,64)).astype('float32')
def data(h,part):
    keys=ids(h,part)
    src='test' if part=='test' else 'train'
    x=[]; eventhash=set()
    for k in keys:
        t,a=events(h,src,k)
        x.append(frame(t,a))
        eventhash.add(hashlib.sha256(t.tobytes()+a.tobytes()).hexdigest())
    print(part,len(keys),'speakers',len(set(map(who,keys))),'unique',len(eventhash),'frames',sum(map(len,x)),flush=True)
    return keys,x,eventhash
class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.conv=nn.Conv1d(64,64,3,dilation=d)
        self.d=d
        self.norm=nn.LayerNorm(64)
        self.drop=nn.Dropout(.1)
    def forward(self,x):
        v=self.conv(F.pad(x.transpose(1,2),(self.d*2,0))).transpose(1,2)
        return x+self.drop(F.gelu(self.norm(v)))
def net():
    return nn.Sequential(nn.Linear(64,64),*(Block(d) for d in [1,2,4,4,4]),nn.Linear(64,12))
def fit():
    check()
    torch.manual_seed(5001)
    with h5py.File(RAW,'r') as h:
        keys,frames,signatures=data(h,'train')
    assert len(keys)==4618
    y=[torch.tensor([1+SYMBOL.index(c) for c in transcript(k)]) for k in keys]
    x=[torch.from_numpy(row) for row in frames]
    m=net()
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,16,eta_min=.0003)
    rng=np.random.default_rng(5001)
    log=[]
    started=time.perf_counter()
    for epoch in range(16):
        order=rng.permutation(len(keys))
        loss=0.
        for j in range(0,len(keys),64):
            ix=order[j:j+64]
            X=nn.utils.rnn.pad_sequence([x[i] for i in ix],batch_first=True)
            Y=torch.cat([y[i] for i in ix])
            xl=torch.tensor([len(x[i]) for i in ix])
            yl=torch.tensor([len(y[i]) for i in ix])
            opt.zero_grad(set_to_none=True)
            v=m(X).log_softmax(-1).transpose(0,1)
            err=F.ctc_loss(v,Y,xl,yl)
            assert torch.isfinite(err)
            err.backward()
            nn.utils.clip_grad_norm_(m.parameters(),5.)
            opt.step()
            loss+=float(err.detach())*len(ix)
        log.append(dict(epoch=epoch+1,loss=loss/len(keys),lr=opt.param_groups[0]['lr']))
        schedule.step()
        print(log[-1],round(time.perf_counter()-started,2),'seconds elapsed',flush=True)
    torch.save(m.state_dict(),WORK/'trigger.pt')
    dump('fitting_ids.json',sorted(signatures))
    table('training.csv',log)
    dump('detector_fit.json',dict(file_sha256=sha(WORK/'trigger.pt'),code_sha256=sha(HERE/'trigger.py'),
        protocol=sha(HERE/'protocol.md'),python=sys.version.split()[0],numpy=np.__version__,torch=str(torch.__version__),h5py=h5py.__version__))
@torch.inference_mode()
def apply(x):
    receipt=read(WORK/'detector_fit.json')
    assert sha(WORK/'trigger.pt')==receipt['file_sha256'] and sha(HERE/'trigger.py')==receipt['code_sha256']
    m=net()
    m.load_state_dict(torch.load(WORK/'trigger.pt',map_location='cpu',weights_only=True))
    m.eval()
    output=[]
    for i in range(0,len(x),64):
        rows=[torch.from_numpy(u) for u in x[i:i+64]]
        p=m(nn.utils.rnn.pad_sequence(rows,batch_first=True)).softmax(-1).numpy()
        output.extend([u[:len(v)].copy() for u,v in zip(p,rows)])
    worst=0.
    for i in np.linspace(0,len(x)-1,32).astype(int):
        n=max(1,len(x[i])//2)
        a=m(torch.from_numpy(x[i][:n])[None]).softmax(-1)[0].numpy()
        worst=max(worst,float(np.max(abs(output[i][:n]-a))))
    assert worst<1.e-4
    return output,worst
if __name__=='__main__':
    fit()
