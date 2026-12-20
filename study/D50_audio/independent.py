"""Post-analysis CPU check. Use the original archive plus the local replay outputs."""
from trigger import *
from scipy.special import expit
from collections import Counter
import frozen
import itertools

def corpus():
    with h5py.File(RAW,'r') as h:
        seen={}
        overlaps=Counter()
        parts={}
        for src in ['train','test']:
            stamps=h[src+'_timestamps']
            addresses=h[src+'_addresses']
            names=[s.decode() for s in h[src+'_labels']]
            assert sorted(names)==sorted(stamps)==sorted(addresses)
            ids=set(map(who,names))
            size=Counter(map(who,names))
            tags=Counter(len(transcript(k)) for k in names)
            parts[src]=dict(recordings=len(names),speakers=len(ids),per_speaker=dict(Counter(size.values())),length=dict(tags))
            for name in names:
                key=hashlib.sha256(stamps[name][:].astype('<f8').tobytes()+addresses[name][:].astype('<i8').tobytes()).digest()
                use=src+('_single' if len(transcript(name))==1 else '_connected')
                if key in seen:overlaps[(seen[key],use)]+=1
                seen[key]=use
        assert not set(read(FROZEN/'data.json')['parts']['test']['subjects']) & (set(read(FROZEN/'data.json')['parts']['train']['subjects'])|set(read(FROZEN/'data.json')['parts']['valid']['subjects']))
    return dict(raw_sha256=sha(RAW),splits=parts,duplicates={str(k):v for k,v in overlaps.items()})

def mode(w,k,x):
    lam=-np.exp(w[k+'raw_lam'])
    a=np.exp(lam/2.)
    b=np.expm1(lam/2.)/lam
    state=np.zeros((len(x),)+a.shape)
    y=np.empty_like(x)
    for j in range(16):
        state=state*a+x[:,j,:,None]*b
        y[:,j,:]=(state*w[k+'mix']).sum(2)
    return y

def unit(w,i,x):
    k='layers.%d.'%i
    v=mode(w,k+'dend.',x@w[k+'proj.weight'].T+w[k+'proj.bias'])
    v=(v-w[k+'norm.running_mean'])/np.sqrt(w[k+'norm.running_var']+1.e-5)
    return expit(v*w[k+'norm.weight']+w[k+'norm.bias']-w[k+'theta'])
def replay(w,x,n,masks):
    # Select the first record of each anonymized speaker, preserving all buffers.
    o=np.r_[0,n.cumsum()]
    u=np.full((2,len(masks),len(n),32),.5)
    out=np.zeros((len(masks),len(x)),dtype='int64')
    for j in range(n.max()):
        b=np.flatnonzero(n>j)
        pos=o[b]+j
        current=x[pos].astype('float64').repeat(2,1)
        for layer in range(2):
            if layer==0:
                p=np.broadcast_to(unit(w,0,current)[None],(len(masks),len(pos),16,32))
            else:
                p=unit(w,1,current.reshape(-1,16,32)).reshape(len(masks),len(pos),16,32)
            retained=u[layer][:,b,:]
            state=np.where(masks[:,None,layer*32:(layer+1)*32],.5,retained)
            current=np.zeros(p.shape,dtype='float64')
            for t in range(16):
                state+=p[:,:,t]
                current[:,:,t]=state>=1.
                state-=current[:,:,t]
            u[layer][:,b,:]=state
        drive=current.reshape(-1,16,32)@w['readout.weight'].T+w['readout.bias']
        y=mode(w,'ro.',drive)[:,1::2].mean(1)
        out[:,pos]=y.argmax(1).reshape(len(masks),len(pos))
    return out

def verify():
    check()
    record=corpus()
    print(record,flush=True)
    with np.load(WORK/'private_inputs.npz',allow_pickle=False) as z:
        x,g,n=z['x'],z['group'],z['counts']
    _,first=np.unique(g,return_index=True)
    select=np.zeros(len(n),dtype=bool)
    select[first]=True
    windows=np.repeat(select,n)
    record.update(utterances_checked=len(first),windows_checked=int(windows.sum()),networks_checked=13,masks_per_network=12)
    masks=list(csv.DictReader((WORK/'masks.csv').open(encoding='utf8')))
    count=0
    for which,i in itertools.chain((('frozen',i) for i in range(10)),(('adapted',i) for i in range(3))):
        seed=129001+i
        m=np.array([[c=='1' for c in r['mask']] for r in masks if int(r['seed'])==seed])
        if which=='frozen':
            w=frozen.weights(i)
            file=WORK/('private_%d.npz'%seed)
        else:
            p=WORK/('adapt_%d.pt'%seed)
            assert sha(p)==read(WORK/'adaptation_lock.json')['weights'][str(seed)]
            w={k:v.numpy().astype('float64') for k,v in torch.load(p,map_location='cpu',weights_only=True).items()}
            file=WORK/('private_adapt_%d.npz'%seed)
        with np.load(file,allow_pickle=False) as z:
            primary=z['pred'][:,windows]
        other=replay(w,x[windows],n[select],m)
        assert np.array_equal(primary,other)
        count+=primary.size
    record.update(paired_decisions=count,mismatches=0)
    print(record,flush=True)
    dump('independent_check.json',record)
if __name__=='__main__':verify()
