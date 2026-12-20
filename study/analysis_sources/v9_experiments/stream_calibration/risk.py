"""Post-hoc diagnostic. Event of interest = recorded center decision changed.
A label-free adverse-set comparator against two low-confidence groups of identical size.
A negative certificate status means some last phase can change the MF verdict.
It does not predict naturally occurring probabilities, and no cross-layer guarantee is claimed.
"""
from summary import *

def ranked(x,k):
    top2=np.sort(np.partition(x,-2,axis=1)[:,-2:],axis=1)
    margin=top2[:,1]-top2[:,0]
    ids=np.argsort(margin,kind='stable')
    pick=np.zeros(len(x),bool);pick[ids[:k]]=True
    assert np.all(margin[pick]<=margin[~pick].min())
    return pick,dict(threshold=float(margin[ids[k-1]]),ties=int((margin==margin[ids[k-1]]).sum()))
def score(keys,group,ref,sp,boot,active):
    # Arrays indexed by fixed network and speaker-grouped recordings.
    rows=[]
    for m in group:
        selected=group[m]&active
        out=active&~group[m]
        a=int(selected.sum());b=int(out.sum())
        caught=int((selected&ref).sum());missed=int((out&ref).sum())
        den=caught+missed
        gap=100.*(caught/den) if den else np.nan
        v0=group['v8_adverse']
        ci=None
        if boot is not None and den:
            # For matched recall difference, denominator is total flips per speaker.
            i=sp
            y=(active&ref)
            hits=np.bincount(i,weights=selected&ref)
            base=np.bincount(i,weights=y&v0)
            rate=boot@np.bincount(i,weights=y)
            coef=100*(boot@np.stack([hits,hits-base],1))/np.maximum(rate[:,None],1)
            lo,hi=np.percentile(coef[rate>0],[2.5,97.5],axis=0)
            ci=[lo[0],hi[0],lo[1],hi[1]]
        if ci is None:ci=[None]*4
        rows.append(dict(**keys,rule=m,n=a+b,selected=a,selected_pct=100*a/(a+b),other=b,
            changed=den,captured=caught,missed=missed,changed_selected_pct=100*caught/a,
            changed_other_pct=100*missed/b,captured_pct=gap,low=ci[0],high=ci[1],
            recall_minus_v8_pp=100*(caught-(active&ref&v0).sum())/den if den else None,
            delta_low=ci[2],delta_high=ci[3]))
    return rows

def run(ds,seeds):
    models=[f'{ds}_{s}'+('_full' if ds=='SSC' else '') for s in seeds]
    d=H/('risk_'+ds+'_'+'_'.join(seeds));d.mkdir(exist_ok=True)
    sets=[];netrows=[];thresholds=[];full=[];rows=[]
    for n in models:
        ref,cal,streams=load(n,True)
        src=np.load(H/('allcarry_'+n)/'source.npz')
        k=int((~ref['sharp']).sum())
        g={'v8_adverse':~ref['sharp']}
        for key in ('mf','rounded'):
            p,th=ranked(src[key],k)
            g[key+'_margin']=p
            thresholds.append(dict(model=n,name=key,k=k,**th))
        assert all(len(ids)==len(ref['ids']) and ids.sum()==k for ids in g.values())
        sets.append(g);full.append((ref,cal,streams))
    B=None
    if ds=='SSC':
        B=np.random.default_rng(93536).multinomial(498,np.ones(498)/498,size=20000).astype('f8')
    for mode in ['last','all']:
        for order in ['mixed','speaker']:
            pooled={k:[] for k in sets[0]}
            yy=[];active=[];speakers=[]
            for model,(r,c,s),g in zip(models,full,sets):
                kv=dict(mode=mode,order=order,model=model)
                flips=np.concatenate([s[mode,order,sid][0]!=r['center'] for sid in range(93532,93535)])
                later=np.concatenate([~s[mode,order,sid][2] for sid in range(93532,93535)])
                sp=np.tile(r['speaker'],3)
                grp={k:np.tile(m,3) for k,m in g.items()}
                netrows.extend(score(dict(**kv,scope='all'),grp,flips,sp,None,np.ones_like(later)))
                yy.append(flips);active.append(later);speakers.append(sp)
                for k in pooled:pooled[k].append(grp[k])
            changed=np.concatenate(yy)
            later=np.concatenate(active)
            sp=np.unique(np.concatenate(speakers),return_inverse=True)[1]
            g={k:np.concatenate(m) for k,m in pooled.items()}
            for scope,include in [('all',np.ones_like(later)),('later',later)]:
                rs=score(dict(mode=mode,order=order,scope=scope),g,changed,sp,B,include)
                rows.extend(rs)
                if scope=='all':
                    print(mode,order,'changed',rs[0]['changed'],'captured_pct',
                          [round(r['captured_pct'],3) for r in rs],'outside_pct',
                          [round(r['changed_other_pct'],4) for r in rs])
    writer(d,'rates',rows);writer(d,'networks',netrows);writer(d,'thresholds',thresholds)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])

