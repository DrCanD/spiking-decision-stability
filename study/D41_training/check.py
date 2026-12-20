"""D41 independent arithmetic checks on the released aggregates."""
import csv, hashlib
from pathlib import Path

BASE=Path(__file__).resolve().parent
def read(stem):
    with (BASE/(stem+'.csv')).open() as f:
        return list(csv.DictReader(f))

def check():
    all_models=read('models')
    fits=read('optimization')
    assert len(all_models)==len({m['sha256'] for m in all_models})==30
    assert len({m['protocol_sha256'] for m in all_models})==1
    assert all_models[0]['protocol_sha256']==hashlib.sha256((BASE/'protocol.md').read_bytes()).hexdigest()
    assert len(fits)==80 and sum(int(r['steps']) for r in fits)==3680
    for key in {(r['seed'],r['epoch']) for r in fits}:
        rows=[r for r in fits if (r['seed'],r['epoch'])==key]
        assert len(rows)==2 and rows[0]['order_sha256']==rows[1]['order_sha256']
        assert set(r['train'] for r in rows)=={'centered','random'}
    for study,n,pure in [('fixed',2531,1440),('detected',592,359)]:
        checks=read(study+'_checks')
        assert len(checks)==30 and len(set(r['input_sha256'] for r in checks))==1
        for r in checks:
            assert (int(r['n']),int(r['stable']),int(r['sessions']),int(r['participants']))==(n,pure,19,9)
            assert float(r['max_reset_score_error_torch_32'])<1e-10
            if study=='fixed' and r['train']=='frozen':
                assert float(r['max_score_error_archive'])<1e-10
        counts=read(study+'_counts')
        summary=read(study+'_summary')
        by_arm={(r['train'],r['mode']):r for r in summary}
        assert len(counts)==810 and len(by_arm)==9
        for key,r in by_arm.items():
            group=[c for c in counts if (c['train'],c['mode'])==key]
            assert len(group)==90
            for metric in ['changes','correct','stable_changes','lost','gained','all_n','stable_n']:
                assert sum(int(c[metric]) for c in group)==int(r[metric])
            assert int(r['all_n'])==n*10 and int(r['stable_n'])==pure*10
            for name,field,den in [('change','changes',n),('accuracy','correct',pure),
                                   ('stable_change','stable_changes',pure)]:
                assert abs(float(r[name])-10*int(r[field])/den)<1e-10
        seeds=read(study+'_seeds')
        assert len(seeds)==90 and all(int(r['predicted_class_count'])==6 for r in seeds)
        contrasts=read(study+'_contrast')
        assert len(contrasts)==27
        for c in contrasts:
            m=c['mode']
            k=c['metric']
            d=float(by_arm[c['train'],m][k])-float(by_arm[c['minus'],m][k])
            assert abs(float(c['diff_pp'])-d)<1e-10
            assert sum(int(c[key]) for key in ('n_lower','n_tied','n_higher'))==10
            assert float(c['ci_low'])<=float(c['ci_high'])
        print(study,'all checks passed. Maximum FP64 discrepancy for reset models on the first 32 windows:',
              max(float(r['max_reset_score_error_torch_32']) for r in checks))

if __name__=='__main__':
    check()
