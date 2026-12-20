"""Rebuild post-outcome certificate coverage and selected cross-budget contrast."""
from check import stats,panel,calibration,collapse,METRICS
from design import np,HERE,Path,SEEDS,REPS,save,load
import argparse

def certificates(folder):
    raw=load(folder/'certificates.csv')
    keyed={(r['policy'],int(r['reset']),int(r['rep']),int(r['seed']),int(r['participant'])):r for r in raw}
    assert len(raw)==len(keyed)==90*(REPS+3)
    decisions={(r['policy'],int(r['reset']),int(r['rep']),int(r['seed']),int(r['participant'])):r
               for r in load(folder/'detected_paired.csv')}
    parts=[]
    coverage={}
    summaries=[]
    for policy,k in [('shared',32),('early',48),('sensitivity',48),('shared',64)]:
        nrep=REPS if policy=='early' else 1
        z=np.zeros((9,3))
        for s in SEEDS:
            for i in range(1,10):
                for t in range(1,nrep+1):
                    r=keyed[policy,k,t,s,i]
                    n,cert,changes=[int(r[f]) for f in ('windows','certified','changes')]
                    assert 0<=changes<=n-cert<=n
                    assert int(r['on_certified'])==int(r['unresolved'])==0
                    match=decisions['early' if k==32 else policy,k,t,s,i]
                    assert (n,changes)==(int(match['windows']),int(match['changes']))
                    assert cert>=int(keyed['shared',32,1,s,i]['certified'])
                    if k==64:
                        assert cert==n
                    z[i-1]+=[n,cert,changes]
        z/=nrep
        windows,cert,changes=z.T
        assert windows.sum()==5920 and (k!=32 or cert.sum()==2748)
        tag=dict(reset_pct=k*100//64,policy=policy)
        for i in range(9):
            parts.append(dict(**tag,participant=i+1,windows=windows[i],certified=cert[i],
                              changes=changes[i],on_certified=0,unresolved=0))
        coverage[policy,k]=cert
        ci=stats(cert,windows,100)
        summaries.append(dict(**tag,windows=windows.sum(),certified=cert.sum(),changes=changes.sum(),
            coverage_pct=ci['estimate'],lower95=ci['lower95'],upper95=ci['upper95'],on_certified=0,unresolved=0))
    s=stats(coverage['sensitivity',48]-coverage['early',48],windows,100)
    contrast=dict(view='detected',left='sensitivity',left_reset=48,right='early',right_reset=48,
                  metric='coverage_pp',**s)
    return parts,summaries,contrast

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--folder',type=Path,default=HERE)
    ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    parts,summaries,coverage=certificates(args.folder)
    contrasts=[]
    for view in ('detected','fixed'):
        data=panel(view,args.folder,calibration())
        left=collapse(data['sensitivity',16],0)
        right=collapse(data['random',48],0)
        for name in ('disagreement_pp','accuracy_pp','mean_abs_events'):
            num,den,scale=METRICS[name]
            assert np.array_equal(left[den],right[den])
            s=stats(left[num]-right[num],left[den],scale)
            contrasts.append(dict(view=view,left='sensitivity',left_reset=16,right='random',right_reset=48,
                                  metric=name,**s))
    contrasts.append(coverage)
    for file,rows in [('certificate_subjects.csv',parts),('coverage.csv',summaries),
                      ('secondary_contrasts.csv',contrasts)]:
        if args.write:
            save(args.folder/file,rows)
        ref=load(HERE/file) if (HERE/file).exists() else load(args.folder/file)
        assert len(rows)==len(ref)
        for a,b in zip(rows,ref):
            assert set(a)==set(b)
            for f,x in a.items():
                if isinstance(x,str):
                    assert x==b[f]
                else:
                    assert abs(float(b[f])-x)<1e-8,(file,f,b[f],x)
        print('verified',file,len(rows))

if __name__=='__main__':
    main()
