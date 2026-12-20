"""D50b only. Adapt the first three archived networks to training-speaker buffers."""
from trigger import *
import frozen as m
import segment as seg
import policies
from streams import ALIGN

def precheck():
    check()
    b=read(HERE/'freeze_b.json')
    assert sha(HERE/'protocol_b.md')==b['protocol_b_sha256']
    assert sha(HERE/'policies.py')==b['policies']
    assert sha(WORK/'calibration.json')==b['calibration']
    assert read(WORK/'calibration.json')['detector']==sha(WORK/'trigger.pt')

def buffers(part,norm):
    assert part in ['train','valid']
    with h5py.File(RAW,'r') as h:
        keys,frames,hashes=data(h,part)
        ev=[events(h,'train',k) for k in keys]
    assert hashes==set(read(WORK/('fitting_ids.json' if part=='train' else 'calibration_ids.json')))
    post,_=apply(frames)
    clocks=[seg.timing(p,.2,7) for p in post]
    feat,cnt,_=seg.segments(ev,clocks,16,4)
    X=m.normalize(feat,norm)
    refs=list(map(transcript,keys))
    if part=='valid':return X,cnt,refs
    keep=(cnt==np.array(list(map(len,refs))))&(cnt==np.array(list(map(len,clocks))))
    x=X[np.repeat(keep,cnt)]
    y=np.array([SYMBOL.index(a) for s,ok in zip(refs,keep) if ok for a in s],dtype='int64')
    assert len(x)==len(y)>0
    q=dict(training_records=len(keys),kept_records=int(keep.sum()),kept_windows=len(y),all_windows=len(X),
        kept_speakers=len(set(who(k) for k,ok in zip(keys,keep) if ok)),symbols_by_class=np.bincount(y).tolist())
    print(q,flush=True)
    dump('adaptation_inputs.json',q)
    return torch.from_numpy(x),torch.from_numpy(y)

class Filter(nn.Module):
    def __init__(self,n,k):
        super().__init__()
        self.raw_lam=nn.Parameter(torch.zeros(n,k))
        self.mix=nn.Parameter(torch.zeros(n,k))
    def forward(self,x):
        a=-self.raw_lam.exp()
        s=torch.arange(x.size(1))
        g=((self.mix*torch.expm1(a)/a)[:,:,None]*torch.exp(a[:,:,None]*s)).sum(1)
        lag=s[:,None]-s
        mat=g[:,lag.clamp_min(0)]*(lag>=0)
        return torch.bmm(mat,x.permute(2,1,0).contiguous()).permute(2,1,0).contiguous()
class Hidden(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.proj=nn.Linear(n,32)
        self.dend=Filter(32,4)
        self.norm=nn.BatchNorm1d(32)
        self.theta=nn.Parameter(torch.zeros(32))
    def forward(self,x):
        v=self.dend(self.proj(x))
        return torch.sigmoid(self.norm(v.reshape(-1,32)).reshape_as(v)-self.theta)
class Digit(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(Hidden(128),Hidden(32))
        self.readout=nn.Linear(32,11)
        self.ro=Filter(11,1)
    def forward(self,x):
        return self.ro(self.readout(self.layers(x))).mean(1)

def convert(net):
    return {k:v.detach().numpy().astype('float64') for k,v in net.state_dict().items()}
def mean_check(net,x):
    w=convert(net)
    net.eval()
    with torch.no_grad():
        teacher=torch.cat([net(torch.from_numpy(x[j:j+512])) for j in range(0,len(x),512)]).numpy()
    zz=m.layer(w,0,x.astype('float64'),1.)
    mf=m.scores(w,m.layer(w,1,zz,1.),1.)
    assert np.max(abs(mf-teacher))<.001
    return float(np.max(abs(mf-teacher))),int((teacher.argmax(1)!=mf.argmax(1)).sum())
def fit():
    precheck()
    started=time.perf_counter()
    norm=m.normalization()
    x,y=buffers('train',norm)
    val=m.reference('valid')['x']
    records=[]
    for i in range(3):
        seed=129001+i
        torch.manual_seed(seed)
        network=Digit()
        src=m.weights(i)
        network.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in src.items()},strict=True)
        error,diff=mean_check(network,val)
        assert diff==0
        rng=torch.Generator().manual_seed(seed)
        optimizer=torch.optim.AdamW(network.parameters(),lr=.002,weight_decay=.0001)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,12,eta_min=.0002)
        network.train()
        for ep in range(12):
            total=0.
            for idx in torch.randperm(len(x),generator=rng).split(256):
                optimizer.zero_grad(set_to_none=True)
                loss=F.cross_entropy(network(x[idx]),y[idx])
                assert torch.isfinite(loss)
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(),1.)
                optimizer.step()
                total+=float(loss.detach())*len(idx)
            records.append(dict(seed=seed,epoch=ep+1,loss=total/len(x),lr=optimizer.param_groups[0]['lr']))
            schedule.step()
            print(records[-1],round(time.perf_counter()-started,1),flush=True)
        torch.save(network.state_dict(),WORK/('adapt_%d.pt'%seed))
    table('adaptation_training.csv',records)
    dump('adaptation_lock.json',dict(code=sha(HERE/'adapt.py'),weights={str(seed):sha(WORK/('adapt_%d.pt'%seed)) for seed in range(129001,129004)}))
    xval,nval,refs=buffers('valid',norm)
    rows=[]
    for i in range(3):
        for key in ['frozen','adapted']:
            net0=Digit()
            if key=='frozen':
                net0.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in m.weights(i).items()},strict=True)
            else:
                net0.load_state_dict(torch.load(WORK/('adapt_%d.pt'%(129001+i)),weights_only=True,map_location='cpu'))
            err,diff=mean_check(net0,xval)
            pr=m.reset(convert(net0),xval)
            values=sum(seg.align(k,seg.text(p)) for k,p in zip(refs,np.split(pr,nval.cumsum()[:-1]),strict=True))
            row=dict(seed=129001+i,mode=key,records=len(refs),reference=sum(map(len,refs)),windows=len(xval),
                mean_field_max_error=err,mean_field_changed=diff)
            row.update(dict(zip(ALIGN,map(int,values))))
            if i==0 and key=='frozen':assert row['edits']==3279 and row['exact']==161
            rows.append(row)
            print(row,flush=True)
    table('adaptation_check.csv',rows)

def replay():
    precheck()
    lock=read(WORK/'adaptation_lock.json')
    assert sha(HERE/'adapt.py')==lock['code'] and (WORK/'adaptation_check.csv').exists()
    assert sha(WORK/'private_inputs.npz')==read(HERE/'freeze_b.json')['inputs']
    assert sha(WORK/'private_reference.npy')==read(WORK/'stream_check.json')['references']
    with np.load(WORK/'private_inputs.npz',allow_pickle=False) as f:
        x,n,group=f['x'],f['counts'],f['group']
    ref=np.load(WORK/'private_reference.npy',allow_pickle=False)
    records=[]; started=time.perf_counter()
    for i in range(3):
        seed=129001+i
        path=WORK/('adapt_%d.pt'%seed)
        assert sha(path)==lock['weights'][str(seed)]
        network=Digit()
        network.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        cases,pred,errs=policies.evaluate(convert(network),x,n,seed)
        rr=policies.aggregate(seed,cases,pred,errs,n,group,ref)
        records.extend(rr)
        np.savez_compressed(WORK/('private_adapt_%d.npz'%seed),pred=pred,errs=errs)
        print(seed,round(time.perf_counter()-started,1),
            [(k,int((pred[j]!=pred[0]).sum()),sum(r['edits'] for r in rr if r['reset']==k and r['replicate']==rep))
             for j,(k,rep,_) in enumerate(cases[:6])],flush=True)
    table('adapted_cells.csv',records)
if __name__=='__main__':
    if sys.argv[1]=='fit':fit()
    elif sys.argv[1]=='replay':replay()
    else:raise ValueError('specify fit or replay')
