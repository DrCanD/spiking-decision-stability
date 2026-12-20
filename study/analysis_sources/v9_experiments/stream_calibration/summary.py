"""Aggregate fixed-network, equally weighted order replicates with cluster bootstrap."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import numpy as np, json, csv, sys
H=Path(__file__).resolve().parent

def writer(d,name,rows):
    with (d/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def grouped(vals,sp,B):
    # Paired bootstrap of the ratio of sums, retaining all seeds and orders for a speaker.
    v,n=np.unique(sp,return_inverse=True)
    a=np.stack([np.bincount(n,weights=x,minlength=len(v)) for x in vals],1)
    if B is None:return None
    rep=B@a
    return rep[:,1:]/rep[:,:1]*100
def stats(pred,ref,mode,scope,at,sp,B):
    y,mf,c,sharp,ev0,event=ref
    m=at&sharp
    pred=pred.astype(int)
    n=int(at.sum())
    row=dict(mode=mode,scope=scope,n=n,certified_n=int(m.sum()),certified_diff=int((m&(pred!=mf)).sum()))
    fv=dict(correct=(pred==y),correct_mf=(mf==y),correct_center=(c==y),vs_center=(pred!=c),
            vs_mf=(pred!=mf),center_vs_mf=(c!=mf),center_loss=((c==y)&(pred!=y)),center_gain=((c!=y)&(pred==y)),
            center_wrong_other=((c!=y)&(pred!=y)&(pred!=c)),mf_loss=((mf==y)&(pred!=y)),
            mf_gain=((mf!=y)&(pred==y)),mf_wrong_other=((mf!=y)&(pred!=y)&(pred!=mf)))
    for k,v in fv.items():
        row[k]=int(v[at].sum());row[k+'_pct']=row[k]/n*100
    assert row['vs_center']==sum(row['center_'+k] for k in ['loss','gain','wrong_other'])
    assert row['vs_mf']==sum(row['mf_'+k] for k in ['loss','gain','wrong_other'])
    row.update(events=int(event[at].sum()),center_events=int(ev0[at].sum()))
    row['events_rel_pct']=(row['events']/row['center_events']-1)*100
    pairs={'disagreement_pp':fv['vs_mf'].astype(int)-fv['center_vs_mf'],'accuracy_pp':fv['correct'].astype(int)-fv['correct_center'],'flip_rate':fv['vs_center']}
    z=grouped([at]+[at*x for x in pairs.values()],sp,B)
    for j,(name,val) in enumerate(pairs.items()):
        row[name]=float(val[at].mean()*100.)
        lo,hi=(None,None) if B is None else np.percentile(z[:,j],[2.5,97.5])
        row[name+'_lo']=lo;row[name+'_hi']=hi
    row['certified_diff_pct']=100*row['certified_diff']/row['certified_n']
    return row
def load(n,include_all):
    l=H/('last_'+n);a=H/('allcarry_'+n)
    test=np.load(l/'test.npz')
    ref={k:test[k] for k in ('ids','speaker','mf','center','labels','sharp')}
    sh=ref['sharp']
    ctr=ref['center']
    ids=ref['ids']
    src=np.load(a/'source.npz')
    for k in ref:
        assert np.array_equal(src[k].argmax(1) if k=='mf' else src['rounded'].argmax(1) if k=='center' else src[k],ref[k])
    cal={}
    for key in ['p128','p0','staggered','selected']:
        j=list(test['codes']).index(str(test['selected']) if key=='selected' else key)
        cal[key]=(test['pred'][:,j],test['last_events'][:,j])
    streams={}
    for order in ('mixed','speaker'):
        for sid in range(93532,93535):
            for m in (['last','all'] if include_all else ['last']):
                z=np.load((a if m=='all' else l)/f'{m}_{order}_{sid}.npz')
                ix=z['order']; restart=z['restart'][ix.argsort()]
                assert np.array_equal(np.sort(ix),np.arange(len(ids)))
                assert np.array_equal(z['pred'][restart],ctr[restart])
                if m=='all':assert np.array_equal(streams['last',order,sid][2],restart)
                if m=='last':assert np.array_equal(z['pred'][sh],ref['mf'][sh])
                streams[m,order,sid]=(z['pred'],z['last_events'],restart)
    return ref,cal,streams
def analyze(ds,seeds,include_all=True):
    models=[f"{ds}_{s}"+('_full' if ds=='SSC' else '') for s in seeds]
    tag=ds+'_'+'_'.join(map(str,seeds))+('' if include_all else '_partial')
    d=H/('summary_'+tag);d.mkdir(exist_ok=True)
    full=[load(n,include_all) for n in models]
    ref=full[0][0]
    for f in full[1:]:
        for k in ['speaker','ids','labels']:assert np.array_equal(f[0][k],ref[k])
    sp=ref['speaker']
    B=None
    if ds=='SSC':
        assert len(np.unique(sp))==498
        B=np.random.default_rng(93536).multinomial(498,np.ones(498)/498,size=20000).astype('f8')
    rows=[];per=[];person=[];orders=[]
    def one(where,key,panel,isstream):
        make=lambda k:np.concatenate([r[k] for r,p,e,e0,first in panel])
        g=lambda k:np.concatenate([item[k] for item in panel])
        words=make('speaker')
        target=(make('labels'),make('mf'),make('center'),make('sharp'),g(3),g(2))
        pred=g(1); first=g(4)
        active=np.ones_like(pred,dtype=bool)
        if len(where)==1:
            per.append(dict(model=where[0],**stats(pred,target,key,'all',active,words,None)))
        if where==models:
            rows.append(stats(pred,target,key,'all',active,words,B))
            if isstream:rows.append(stats(pred,target,key,'later',~first,words,B))
            if ds=='SHD':
                for s in np.unique(words):
                    person.append(dict(speaker=s,**stats(pred,target,key,'all',words==s,words,None)))
        if isstream and where==models:
            several=np.stack([p for r,p,e,e0,first in panel]).reshape(len(models),3,-1)
            variation=(several!=several[:,0:1]).any(1)
            orders.append(dict(mode=key,n=variation.size,changed=variation.sum(),changed_pct=100*variation.mean()))
    for key in full[0][1]:
        allp=[]
        for name,(r,c,s) in zip(models,full):
            pp=[(r,*c[key],c['p128'][1],np.zeros_like(sp,dtype=bool))]
            if len(models)>1:one([name],key,pp,False)
            allp+=pp
        one(models,key,allp,False)
    for m,order in sorted({(k[0],k[1]) for k in full[0][2]}):
        allp=[]
        for name,(r,c,s) in zip(models,full):
            pp=[(r,s[m,order,sid][0],s[m,order,sid][1],c['p128'][1],s[m,order,sid][2]) for sid in range(93532,93535)]
            if len(models)>1:one([name],m+'_'+order,pp,True)
            allp+=pp
        one(models,m+'_'+order,allp,True)
    writer(d,'pooled',rows);writer(d,'networks',per);writer(d,'across_orders',orders)
    if person:writer(d,'speakers',person)
    for r in rows:print(r['mode'],r['scope'],r['n'],r['vs_center'],round(r['vs_center_pct'],4),r['certified_diff'],round(r['vs_mf_pct'],4),round(r['correct_pct'],4),round(r['events_rel_pct'],3))
if __name__=='__main__':analyze(sys.argv[1],sys.argv[3:],sys.argv[2]=='all')


