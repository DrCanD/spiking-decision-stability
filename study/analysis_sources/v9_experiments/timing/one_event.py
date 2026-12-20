"""Independent point-data replay with ordinary NumPy and exact prefix checks."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from independent import HERE,ROOT,OUT,trains,np
name='SHD_42'
a=np.load(ROOT/name/'readout.npz')
W,q,bias=a['W'],a['q'],a['bias']
idx=int(np.flatnonzero(a['ids']==919)[0]);p=np.load(ROOT/name/'p_last.npy',mmap_mode='r')[idx].T
u=np.full(len(p),0.5);u[10]=0
def replay(phase):
    z=np.diff(np.floor(p.cumsum(1)+phase[:,None]),axis=1,prepend=0).astype(np.int64)
    return z, ((z.T@W.T+bias)*q).sum(0)
z,s=replay(u);h,b=replay(np.full(len(p),0.5))
for i,row in enumerate(p):
    choices,center,ok=trains(row)
    assert np.array_equal(h[i],center) and np.array_equal(z[i],center if i!=10 else choices[0])
    if i==10:assert ok[0]
assert np.array_equal(z.sum(1),h.sum(1)) and h.sum()==5990
assert np.array_equal(np.argwhere(h-z==1),[[10,70]]) and np.array_equal(np.argwhere(z-h==1),[[10,95]])
assert np.max(abs(b-a['rounded'][idx]))<1e-10
assert a['mf'][idx].argmax()==a['labels'][idx]==b.argmax()==15 and s.argmax()==2
print('SHD42 #919. Speaker',a['speaker'][idx],'held',a['held'][idx],'spikes',h.sum(),'neuron events',h[10].sum(),
      'top classes',b.argmax(),s.argmax(),'margin',b[15]-b[2],s[15]-s[2], 'counter vector 0/256 vs 128/256')
np.savez_compressed(OUT/'one_event_919.npz',ids=a['ids'][idx],p=p,u=u,W=W,q=q,bias=bias,center=h.astype('B'),
                    witness=z.astype('B'),center_scores=b,witness_scores=s,label=a['labels'][idx],mf=a['mf'][idx])
