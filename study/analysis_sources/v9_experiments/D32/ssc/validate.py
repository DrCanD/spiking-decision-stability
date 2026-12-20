"""Independent input-to-decision replay for all matched changes and first exact witnesses."""
from run import *
def witness(p,code):
    code=np.ascontiguousarray(code)
    P=np.ascontiguousarray(p.transpose(0,2,1))
    N,H,T=P.shape
    z=np.empty_like(P,'u1');center=np.empty_like(z);debug=np.empty((N,H))
    assert lib.replay(N,H,T,*ptr(P,code,z,center,debug))==0
    return z.transpose(0,2,1)
def validate(seed):
    t0=time.perf_counter()
    root=R/'main'/f'SSC_{seed}'
    panel=dict(np.load(checked(R/'panel.npz')))
    a=dict(np.load(checked(R/f'SSC_{seed}.npz')))
    model=Model(a)
    m=json.loads((root/'run.json').read_bytes())
    assert m['raw_sha']==sha(root/'raw.npz') and m['starts_sha']==sha(root/'starts.npy')
    d=dict(np.load(root/'raw.npz'));starts=np.load(root/'starts.npy')
    history=gpu(panel['val']);pre=model.forward(op(history,model.layers[0]),.5)[2]
    assert np.array_equal(cpu(pre),starts[1:])
    z=d['verdict'];direct=d['direct']
    matched=(direct!=d['center'])|(direct!=d['mf'])
    matched[0]=False
    exact=np.zeros_like(matched)
    for ref in [d['center'],d['mf']]:
        adverse=(direct!=ref)|(z<0)
        for j in [0,1]:
            idx=adverse[j:].argmax(0)+j
            rows=np.flatnonzero(adverse[j:].any(0))
            i=idx[rows]
            exact[i,rows]|=(direct[i,rows]==ref[rows])&(z[i,rows]<0)
    exact[0]|=z[0]<0
    ix,jx=np.where(exact|matched)
    stored=gpu(starts)
    x=gpu(panel['test'])
    pred=np.zeros(len(ix),'i4');canonical=np.zeros(len(ix),'i4')-1
    scores=np.full((len(ix),35),np.nan)
    maxerr=0.;same=0;new=0;minloss=1e3
    for s in chunks(len(ix),64):
        u=stored[ix[s]]
        p,raw,_=model.forward(op(x[jx[s]],model.layers[0]),u)
        obs=cpu(raw)
        expected=d['scores'][ix[s],jx[s]]
        maxerr=max(maxerr,float(abs(obs-expected).max()))
        assert np.array_equal(expected.argmax(1),obs.argmax(1))
        pred[s]=obs.argmax(1)
        sel=np.flatnonzero(exact[ix[s],jx[s]])
        if len(sel):
            i,j=ix[s][sel],jx[s][sel]
            zz=witness(cpu(p[sel]),d['code'][i,j])
            # Recompute all scores without torch and confirm the designated target loses to the saved rival.
            scr=((zz.astype('d')@a['W'].T+a['bias'])*a['q']).sum(1)
            g=np.arange(len(scr))
            gap=scr[g,d['rival'][i,j]]-scr[g,direct[i,j]]
            assert np.all(gap>m['guard'])
            minloss=min(minloss,float(gap.min()))
            pos=np.arange(s.start,s.stop)[sel]
            canonical[pos]=scr.argmax(1)
            same+=int(np.sum(canonical[pos]==d['witness'][i,j]))
            new+=int(np.sum(canonical[pos]!=d['witness'][i,j]))
            scores[pos]=scr
    assert maxerr<1e-9 and new==0
    report=dict(seed=seed,validation_predecessors=len(pre),exact_first=int(exact.sum()),
                all_matched_center_or_mf=int(matched.sum()),forward_replays=len(ix),exact_same_winner=same,
                other_strict_winner=new,max_matched_score_error=maxerr,min_strict_reversal=minloss,
                min_prefix_gap=model.gap,near_integer_replays=model.near,elapsed_s=time.perf_counter()-t0)
    np.savez_compressed(root/'validated.npz',ctx=ix,row=jx,matched=matched[ix,jx],
                        exact=exact[ix,jx],direct=pred,actual=canonical,adverse_scores=scores)
    save(report,root/'validation.json')
    print(report,flush=True)
if __name__=='__main__':
    for seed in [42,123,999]:validate(seed)


