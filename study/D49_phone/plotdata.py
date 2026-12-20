"""Build the triggered-window figure input, including descriptive participant intervals."""
from check import stats
from design import HERE,Path,load,save,np
import argparse

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    rows=[]
    def add(file,summary,metric,source,numerator,denominator,scale,only=None):
        raw=load(HERE/file)
        for ref in load(HERE/summary):
            if ref.get('view','detected')!='detected':
                continue
            k=int(ref['reset_pct'])*64//100
            p=ref['policy']
            if only and (k,p) not in only:
                continue
            group=[r for r in raw if r.get('view','detected')=='detected' and
                   r['reset_pct']==ref['reset_pct'] and r['policy']==p]
            assert [int(r['participant']) for r in group]==list(range(1,10))
            num=np.array([float(r[numerator]) for r in group])
            den=np.array([float(r[denominator]) for r in group])
            s=stats(num,den,scale)
            assert abs(s['estimate']-float(ref[source]))<1e-10
            if metric=='certified_pct':
                assert all(abs(s[f]-float(ref[f]))<1e-10 for f in ('lower95','upper95'))
            rows.append(dict(metric=metric,reset_count=k,policy=p,numerator=num.sum(),
                denominator=den.sum(),estimate=s['estimate'],lower95=s['lower95'],upper95=s['upper95']))
    add('subjects.csv','summary.csv','changed_pct','disagreement_pct','changes','windows',100)
    add('subjects.csv','summary.csv','mean_abs_events','mean_abs_events','error_sum','tuples',1,
        [(16,'sensitivity'),(48,'random')])
    add('certificate_subjects.csv','coverage.csv','certified_pct','coverage_pct','certified','windows',100)
    assert len(rows)==23
    save(args.output,rows)

if __name__=='__main__':
    main()
