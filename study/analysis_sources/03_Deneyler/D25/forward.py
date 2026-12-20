"""D25: freeze numerical probabilities of the last layer and linear readout."""
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import json,time,sys,hashlib
HERE=Path(__file__).resolve().parent
P=HERE.parent
sys.path.insert(0,str(P/'D21/primary'))
import engine as E
from engine import digest
D11=P/'D11B_Yuksek_Dogruluk'
D13=P/'D13_Esit_Butce'
XHASH={'SHD':'3b9a9308cd0f564c325365360db8748d9b33686aeccadcd773135fe50e775a9d','SSC':'aca27b0dbec18315d70c60bc910fd47e28f3814f4f7f595f024c895ed2140fe9'}

def impulse(w,k,zb):
    if k+'raw_lam' in w:return E.impulse(w,k)
    if k+'r_raw' in w:
        a=torch.polar(w[k+'r_raw'].sigmoid(),w[k+'theta_p'])
        mix=torch.complex(w[k+'mix_re'],w[k+'mix_im'])
    else:
        a=w[k+'a_raw'].sigmoid()
        mix=w[k+'mix']
    lag=torch.arange(100,dtype=torch.double,device=a.device)
    return ((mix*(1-a) if zb else mix)[...,None]*torch.exp(a.log()[...,None]*lag)).sum(1).real

class Net:
    def __init__(self,state,L,beta,zb,device):
        w={k:v.to(device=device,dtype=torch.double) for k,v in state.items()}
        self.blocks=[]
        t=torch.arange(100,device=device)
        lag=t[:,None]-t[None,:]
        for n in range(L):
            k=f'layers.{n}.'
            g=impulse(w,k+'dend.',zb)
            K=(g[:,lag.clamp_min(0)]*(lag>=0)).contiguous()
            scale=beta*w[k+'norm.weight']/(w[k+'norm.running_var']+1e-5).sqrt()
            offset=beta*(w[k+'norm.bias']-w[k+'theta'])
            self.blocks.append((w[k+'proj.weight'],w[k+'proj.bias'],K,w[k+'norm.running_mean'],scale,offset))
        self.W=w['readout.weight'];self.bias=w['readout.bias']
        self.q=impulse(w,'ro.',zb).cumsum(1).flip(1).T.contiguous()/100
    def scores(self,x):return (F.linear(x,self.W,self.bias)*self.q).sum(1)
    def run(self,x):
        a=b=x; gap=torch.tensor(1.,device=x.device,dtype=torch.double)
        for l,(W,bias,K,mu,scale,offset) in enumerate(self.blocks):
            def op(y):
                m=F.linear(y,W,bias)
                out=torch.bmm(K,m.permute(2,1,0).contiguous())
                return ((out.permute(2,1,0).contiguous()-mu)*scale+offset).sigmoid()
            a=op(a)
            p=a if l==0 else op(b)
            b,near,err=E.spikes(p,True)
            if err.any():raise ValueError('non-binary')
            if l+1<len(self.blocks):gap=torch.minimum(gap,near.min())
        return p,self.scores(a),self.scores(p),self.scores(b),gap,near.min()

@torch.no_grad()
def run(name):
    start=time.monotonic()
    dataset,seed,*extra=name.split('_');seed=int(seed);ref=(seed==71001)
    assert dataset in XHASH and (seed in [42,123,999] or ref and dataset=='SHD')
    device='cuda';torch.set_num_threads(2)
    out=HERE/name;out.mkdir(exist_ok=False)
    shd=dataset=='SHD'
    path=D11/f'{dataset.lower()}100_test.npy'
    assert digest(path)==XHASH[dataset]
    x=np.load(path,mmap_mode='r')
    held=P/'D23/primary/shd_all.npz'
    assert digest(held)=='3978347df2b45986f453b7773633865b792495591ac7c875dafd94d05dc01f2a'
    hold=np.load(held)
    if ref:
        archive=held;ck=E.CHECKPOINT;state=E.load();L=2;H=256;beta=5.;zb=True
        ids=np.flatnonzero(hold['unseen']);speaker=hold['speaker'];labels=hold['labels']
        mf0,rd0=hold['winner'],hold['rounded']
    else:
        archive=D13/'raw'/f"{'shd' if shd else 'ssc_large'}_{seed}.npz"
        a=np.load(archive);meta=json.loads(str(a['metadata']))
        ck=D11/'agirliklar'/f"en_iyi_{'d4cdafcb7e' if shd else '7bdbc6e4bd'}_s{seed}.pt"
        assert digest(ck)==meta['model_sha256']
        raw=torch.load(ck,weights_only=True,map_location='cpu')
        cfg=raw['cfg'];state=raw['state'];L=cfg['n_layers'];H=cfg['n_hidden']
        beta=float(meta['beta']);zb=cfg['zoh_b']
        assert (L,H,beta)==((3,512,8.) if shd else (6,1024,12.))
        assert cfg['norm_type']=='batchnorm' and cfg['readout_pool']=='mean' and cfg['dt_factor']==1
        speaker=a['speakers'];labels=a['y'];mf0=a['mf100'];rd0=a['d2_100']
        ids=np.arange(len(labels))
        assert np.array_equal(ids,a['ids'])
        if shd:
            assert np.array_equal(labels,hold['labels']) and np.array_equal(speaker,hold['speaker'])
        elif not extra:
            rng=np.random.default_rng(72501)
            ids=np.sort([rng.choice(np.flatnonzero(speaker==s)) for s in np.unique(speaker)])
            assert len(ids)==498
        else:assert extra==['full']
    print(name,len(ids),L,H,beta,torch.cuda.get_device_name(0),flush=True)
    net=Net(state,L,beta,zb,device)
    pstore=np.lib.format.open_memmap(out/'p_last.npy',mode='w+',shape=(len(ids),100,H),dtype='d')
    arrays={k:[] for k in ('mf','mixed','rounded')};gaps=[];times=[]
    for off in range(0,len(ids),32):
        sel=ids[off:off+32]
        t=torch.as_tensor(x[sel],device=device,dtype=torch.double)
        torch.cuda.synchronize()
        t0=time.perf_counter()
        p,mf,mix,rd,gap,last=net.run(t)
        torch.cuda.synchronize();times.append(time.perf_counter()-t0)
        pstore[off:off+len(sel)]=p.cpu().numpy()
        for k,r in zip(arrays,(mf,mix,rd)):arrays[k].append(r.cpu().numpy())
        gaps.append([gap.item(),last.item()])
        if (off//32+1)%32==0:
            msg=f"{name} {off+len(sel)}/{len(ids)} {time.monotonic()-start:.3f} s"
            print(msg,flush=True)
            with (out/'progress.log').open('a') as f: print(msg,file=f)
    pstore.flush()
    arrays={k:np.concatenate(v) for k,v in arrays.items()}
    assert all(np.isfinite(v).all() for v in arrays.values())
    q=net.q.cpu().numpy();W=net.W.cpu().numpy();bias=net.bias.cpu().numpy()
    mf=arrays['mf'].argmax(1);rd=arrays['rounded'].argmax(1)
    metadata=dict(model=name,n=len(ids),hidden=H,L=L,beta=beta,zb=zb,checkpoint=ck.name,ck_sha=digest(ck),x_sha=XHASH[dataset],archive=str(archive.relative_to(P)),archive_sha=digest(archive),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),earlier_gap=min(a for a,b in gaps),center_gap=min(b for a,b in gaps),gpu_seconds=sum(times),mf_changes_vs_archive=int((mf!=mf0[ids]).sum()),rounded_changes_vs_archive=int((rd!=rd0[ids]).sum()))
    if ref:
        j=hold['rivals'][ids]
        delta=arrays['mixed'][np.arange(len(ids)),mf,None]-np.take_along_axis(arrays['mixed'],j,axis=1)
        metadata['D23_mix_max_error']=float(np.abs(delta-hold['mixed_margin'][ids]).max())
        assert metadata['D23_mix_max_error']<1e-9 and not metadata['mf_changes_vs_archive'] and not metadata['rounded_changes_vs_archive']
    np.savez(out/'readout.npz',**arrays,q=q,W=W,bias=bias,ids=ids,labels=labels[ids],speaker=speaker[ids],held=hold['unseen'][ids] if shd else np.ones(len(ids),bool),original_mf=mf0[ids],original_rounded=rd0[ids],batch_seconds=times)
    metadata.update(p_sha=digest(out/'p_last.npy'),readout_sha=digest(out/'readout.npz'),wall_seconds=time.monotonic()-start)
    (out/'forward.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:run(name)
