"""Synchronized audit timing for the existing two bounded 5000x5000 TF32-mode grids."""
import time,json
import torch,numpy as np
from d33_grid import D,threshold,transform,integer_weights

def timed(fn,*args):
    torch.cuda.synchronize()
    t=time.perf_counter()
    out=fn(*args)
    torch.cuda.synchronize()
    return out,time.perf_counter()-t
def common(p):
    T=torch.cat([threshold(chunk) for chunk in p.split(100)])
    lo=(T<=0).sum(1,dtype=torch.uint8)
    hi=(T<D).sum(1,dtype=torch.uint8)
    assert (hi-lo).max()<=1
    cut=torch.where(T>0,T,D).amin(1)
    return lo,hi,cut
def transform_and_scale(v,m):
    u=transform(v,m)
    a=torch.floor(u.double()*D).long()
    assert a.min()>=0 and a.max()<D
    return a.contiguous()
def screen(lo,hi,r,A):
    # Rounding error bound 8192 in the 2^40 scale, as in the main grid.
    a=lo.reshape(-1,512,4).sum(2,dtype=torch.int32).double()
    b=hi.reshape(-1,512,4).sum(2,dtype=torch.int32).double()
    z=a@A
    assert torch.equal(z.argmax(1),r)
    m=z.gather(1,r[:,None])-z
    for k in range(10):
        ix=(r==k)
        m[ix]+=(b[ix]-a[ix])@torch.minimum(A[:,k,None]-A,torch.zeros_like(A))
    m.scatter_(1,r[:,None],float('inf'))
    return m.amin(1)>8192
def evaluate(lo,cut,V,A):
    # Same kernel, batch size, score precision and tie guard in both conditions.
    n=len(V)
    ans=torch.empty((len(lo),n),dtype=torch.uint8,device='cuda')
    near=torch.empty((len(lo),n),dtype=torch.bool,device='cuda')
    for j in range(0,len(lo),12):
        i=slice(j,j+12)
        c=lo[i,None,:]+(V[None]>=cut[i,None,:])
        cnt=c.view(c.shape[0],n,512,4).sum(3,dtype=torch.int32)
        top=torch.topk(cnt.double()@A,2,dim=2)
        near[i]=top.values[:,:,0]-top.values[:,:,1]<=8192.
        ans[i]=top.indices[:,:,0].byte()
    assert not near.any()
    return ans
def prune(lo,cut,V,A,r,safe):
    keep=~safe
    ans=r.byte()[:,None].expand(-1,len(V)).clone()
    ans[keep]=evaluate(lo[keep],cut[keep],V,A)
    return ans
def run():
    torch.set_grad_enabled(False)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    z=np.load('tf/reset.npz')
    g=np.load('grid_pc/tf_clip.npz')
    targets=g['targets'];prior=g['predecessors']
    # Timings begin with device-resident currents, prior states and weights.
    R,Q=integer_weights(z['ee'],z['ie'],z['ei'])
    assert abs(R).sum(1).max()*16<2**51
    A=torch.tensor(R.T.copy(),device='cuda',dtype=torch.float64)
    p=torch.from_numpy(np.load('tf/cur.npy',mmap_mode='r')[targets]).cuda()
    v=torch.from_numpy(np.load('tf/v.npy',mmap_mode='r')[prior]).cuda()
    ref=torch.tensor(g['ref'],dtype=torch.long,device='cuda')
    data=dict(device=torch.cuda.get_device_name(),n_targets=len(targets),n_predecessors=len(prior),
        inputs='Frozen LIF currents, reference decisions, prior voltages, R and labels resident on GPU. No image inference, disk or host transfer.',
        output='5000 x 5000 class table on GPU with top-two guard',rows=[])
    # Short warm-up on a prefix of existing targets only.
    common(p[:100])
    (lo,hi,cut),ts=timed(common,p)
    data['threshold_seconds']=ts
    print('common',ts,flush=True)
    for m in ('clip','fraction'):
        h=np.load('grid_pc/tf_'+m+'.npz')
        assert np.array_equal(h['ref'],g['ref']) and np.array_equal(h['targets'],targets) and np.array_equal(h['predecessors'],prior)
        expected=torch.from_numpy(h['classes']).cuda()
        V,prep=timed(transform_and_scale,v,m)
        safe=screen(lo,hi,ref,A)
        evaluate(lo[:120],cut[:120],V,A)
        prune(lo[:120],cut[:120],V,A,ref[:120],safe[:120])
        assert np.array_equal(safe.cpu().numpy(),h['certified'])
        for rep in range(3):
            full,t_full=timed(evaluate,lo,cut,V,A)
            safe,t_cert=timed(screen,lo,hi,ref,A)
            out,t_prune=timed(prune,lo,cut,V,A,ref,safe)
            assert torch.equal(full,out) and torch.equal(out,expected)
            row=dict(mode=m,rep=rep+1,shared_threshold=ts,shared_transform=prep,n_skipped=int(safe.sum())*len(V),
                     full=t_full,screen=t_cert,remainder=t_prune,screened=t_cert+t_prune,
                     speedup=t_full/(t_cert+t_prune),speedup_including_shared=(ts+prep+t_full)/(ts+prep+t_cert+t_prune),
                     different=0)
            print(row,flush=True)
            data['rows'].append(row)
            with open('timing.json','w') as fd:json.dump(data,fd,indent=2)
if __name__=='__main__':run()
