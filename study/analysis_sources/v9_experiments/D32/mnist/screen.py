"""Compare exhaustive minimization, a recursive group certificate and exact first witnesses."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze import *
class Family:
    def __init__(self,model,v,f):
        self.f=f;self.ref=v['reference']
        self.lo=v[f+'_lo'];self.hi=v[f+'_hi']
        self.lower=v[f+'l'];self.upper=v[f+'u']
        self.exact=np.array_equal(self.upper,self.lower)
        self.shape=self.lo.shape[:2]
        self.A,self.B=sf.scale(model)
        # Positive coefficients use the low endpoint, negative coefficients the high.
        self.coeff=self.A[:,None]-self.A[None,:]
        self.dp=np.ascontiguousarray(np.maximum(self.coeff,0))
        self.dm=np.ascontiguousarray(np.minimum(self.coeff,0))
        self.bias=self.B[:,None]-self.B[None,:]
        assert np.all(self.hi>=self.lo)
        self.pref=np.arange(len(self.ref))
    def box(self,w,lo,hi):
        # Bound every rival over the larger coordinate box containing all reached counts.
        y=np.einsum('bi,bji->bj',lo,self.dp[w],dtype=np.int64)+np.einsum('bi,bji->bj',hi,self.dm[w],dtype=np.int64)+self.bias[w]
        y[np.arange(len(w)),w]=1<<62
        return y.min(1)
    def leaf(self,ii,j):
        w=self.ref[ii]
        lo=self.lo[ii,j];hi=self.hi[ii,j]
        if self.f=='m' and self.exact:
            s=lo@self.A.T+self.B
            base=s[np.arange(len(ii)),w]
            s[np.arange(len(ii)),w]=-(1<<62)
            lower=base-s.max(1)
        else:lower=self.box(w,lo,hi)
        upper=lower if self.exact else self.upper[ii,j]
        return lower,upper
    def verify(self):
        for j in range(self.shape[1]):
            l,u=self.leaf(self.pref,j)
            assert np.array_equal(l,self.lower[:,j])
            assert np.array_equal(u,self.upper[:,j])
        # Every binary group must be an enclosure of the stored exact lower bounds.
        m=2
        while m<=self.shape[1]:
            for j in range(0,self.shape[1],m):
                lo=self.lo[:,j:j+m].min(1);hi=self.hi[:,j:j+m].max(1)
                r=self.box(self.ref,lo,hi)
                assert np.all(r<=self.lower[:,j:j+m].min(1))
            m*=2
    def solve(self,kind):
        n,k=self.shape
        state=np.ones(n,'b')
        seen=group=safe=stop=0
        def visit(ix,left,right):
            nonlocal seen,group,safe,stop
            width=right-left
            if kind!='direct':
                used=state[ix]==-1
                stop+=int(used.sum())*width
                ix=ix[~used]
            if not len(ix):return
            if width==1:
                seen+=len(ix)
                l,u=self.leaf(ix,left)
                state[ix]=np.minimum(state[ix],np.where(l>ib.R,1,np.where(u< -ib.R,-1,0)))
                return
            if kind=='groups':
                group+=len(ix)
                lo=self.lo[ix,left:right].min(1);hi=self.hi[ix,left:right].max(1)
                lb=self.box(self.ref[ix],lo,hi)
                safe+=int((lb>ib.R).sum())*width
                ix=ix[lb<=ib.R]
            mid=(left+right)//2
            visit(ix,left,mid);visit(ix,mid,right)
        start=time.perf_counter()
        visit(self.pref,0,k)
        elapsed=time.perf_counter()-start
        eq=np.where((self.lower>ib.R).all(1),1,np.where((self.upper< -ib.R).any(1),-1,0))
        assert np.array_equal(state,eq)
        assert seen+safe+stop==n*k
        return dict(scheme=kind,seconds=elapsed,ntargets=n,pairs=n*k,exact_pairs=seen,group_nodes=group,pruned_by_box=safe,
                    stopped_after_negative=stop,saved_steps=n*k-seen-group,offgrid_upper_reused=not self.exact,
                    **signs(state))
def main(name,label):
    d=HERE/label/name/'analysis'
    net=Net(name);rows=[]
    for mode in [1,2,3]:
        v=zload(d/f'mode{mode}.npz')
        for f in ['m','h']:
            family=Family(net,v,f)
            family.verify()
            times={kind:[] for kind in ['direct','groups','first']}
            for r in range(3):
                kinds=list(times)
                for kind in kinds[r:]+kinds[:r]:
                    s=family.solve(kind)
                    times[kind].append(s)
            for kind,out in times.items():
                q=out[0].copy()
                q['seconds']=float(np.median([a['seconds'] for a in out]))
                q['min_time']=min(a['seconds'] for a in out)
                q['max_time']=max(a['seconds'] for a in out)
                rows.append(dict(model=name,mode=mode,family=f,**q))
            print(stamp(),name,mode,f,'direct/groups/first',[(z['exact_pairs'],z['group_nodes'],round(z['seconds'],3)) for z in rows[-3:]],flush=True)
    writecsv(d/'screening.csv',rows)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
