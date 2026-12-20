from pathlib import Path
import os
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import csv,hashlib,json
import numpy as np
H=Path(__file__).resolve().parent
SEEDS=[42,123,999,2027,31415,17,73,211,1013,4093]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def write(name,rows):
    with (H/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def evaluate(name,scope,y,u,age,p,sharp,center_sharp,use,with_ci=False):
    v=use;cnt=v.sum();known=v&(y>=0);n=known.sum()
    assert cnt>0
    center=p[1];mf=p[0];first=p[2]
    stem=dict(scope=scope,group=name,n=cnt,n_scored=n,models=len(np.unique(seed_ids[v])),subjects=len(np.unique(u[v])))
    people=np.unique(u)
    if with_ci:
        assert len(people)==9
        B=np.random.default_rng(13419).multinomial(9,np.ones(9)/9,size=20000).astype('d')
        def boot(mask,value):
            m=np.bincount(u,weights=mask,minlength=31)[people]
            a=np.bincount(u,weights=mask*value,minlength=31)[people]
            den=B@m
            return np.percentile((B@a)[den>0]/den[den>0]*100,[2.5,97.5])
    re=[]
    for k,pred in zip(modes,p):
        obj=dict(**stem,mode=k)
        series={'change':(pred!=center),'change_mf':pred!=mf,
                'correct':pred==y,'loss':(center==y)&(pred!=y),'gain':(center!=y)&(pred==y),
                'wrong_other':(center!=y)&(pred!=y)&(pred!=center),'vs_first':pred!=first}
        for key,a in series.items():
            m=known if key in ['correct','loss','gain','wrong_other'] else v
            obj[key]=int(a[m].sum())
            obj[key+'_pct']=float(100*a[m].mean()) if m.any() else None
        assert obj['loss']+obj['gain']+obj['wrong_other']==((pred!=center)&known).sum()
        obj.update(delta_pp=100*(obj['gain']-obj['loss'])/n if n else None)
        if with_ci:
            obj['change_low'],obj['change_high']=boot(v,series['change'])
            if n:obj['delta_low'],obj['delta_high']=boot(known,series['gain'].astype(int)-series['loss'])
            else:obj['delta_low']=obj['delta_high']=None
        for mask,cname,chosen in [(sharp,'mf',mf),(center_sharp,'center',center)]:
            c=v&mask; r=v&~mask
            obj[cname+'_protected']=c.sum()
            obj[cname+'_protected_pct']=100*c.sum()/cnt
            obj[cname+'_changed_protected']=((pred!=chosen)&c).sum()
            obj[cname+'_changed_risky']=((pred!=chosen)&r).sum()
            obj[cname+'_rate_protected']=100*obj[cname+'_changed_protected']/c.sum() if c.any() else None
            obj[cname+'_rate_risky']=100*obj[cname+'_changed_risky']/r.sum() if r.any() else None
        re.append(obj)
    return re
primary=[];users=[];seeds=[];history=[];quality=[];actors=[];check={'seed_count':len(SEEDS),'reference_n':0,'source_mf_differences':0,'source_center_differences':0,'replay_outputs':0,'replay_mismatches':0,'max_replay_error':0,'unresolved':0}
for ds in ('stream','reference'):
    source=H/(ds+'.npz');data=np.load(source)
    bundle=[]
    for seed in SEEDS:
        raw=H/'runs'/f'{ds}_{seed}.npz';z=np.load(raw);q=read(raw.with_suffix('.json'))
        assert q['protocol']==sha(H/'protocol.md') and q['code']==sha(H/'stream.py')
        assert q['source']==sha(source) and sha(raw)==q['result']
        modes=z['names'].tolist()
        assert not any(q['extra'][k]['unresolved'] for k in ['MF','center'])
        assert np.array_equal(z['pred'],z['scores'].argmax(2))
        for target,j in [('MF',0),('center',1)]:
            mask=z[target+'_sharp'];assert (z['pred'][3,mask]==z['pred'][j,mask]).all()
        if ds=='stream':
            audit=read(H/'runs'/f'replay_{seed}.json')
            assert audit['source']==q['result'] and audit['weights']==q['weights'] and audit['code']==sha(H/'replay.py')
            check['replay_outputs']+=audit['windows']*len(modes)
            check['replay_mismatches']+=sum(audit['mismatch']);check['max_replay_error']=max(check['max_replay_error'],max(audit['max_abs_err']))
        else:
            check['reference_n']+=q['n']
            check['source_mf_differences']+=q['extra']['archive_MF_mismatch']
            check['source_center_differences']+=q['extra']['archive_center_mismatch']
        bundle.append({k:z[k] for k in ['pred','scores','age','MF_sharp','center_sharp']})
        quality.append(dict(dataset=ds,seed=seed,n=q['n'],gap=q['min_gap'],seconds=q['seconds'],check_mf=q['extra'].get('archive_MF_mismatch'),check_center=q['extra'].get('archive_center_mismatch'),replay_error=max(audit['max_abs_err']) if ds=='stream' else None))
    vv=lambda k:np.tile(data[k],len(SEEDS))
    y=vv('label');u=vv('user');pred=np.concatenate([z['pred'] for z in bundle],axis=1)
    stack=lambda k:np.concatenate([z[k] for z in bundle])
    age=stack('age');sharp=stack('MF_sharp');c_sharp=stack('center_sharp');seed_ids=np.repeat(SEEDS,len(data['x']))
    eligible=(y>=0)
    if ds=='stream':
        main=vv('lane')==0
        scopes={'stable':main&eligible,'all':main,'stable_post_initial':main&eligible&(age>0),'post_initial':main&(age>0),
                'overlap_stable':eligible,'overlap_all':np.ones(len(y),bool),'includes_transition':main&vv('has_transition'),
                'includes_unlabelled':main&vv('unlabelled')}
    else:scopes={'reference':eligible,'reference_later':eligible&(age>0)}
    for k,scope in scopes.items():
        rec=lambda key,mask,ci=False:evaluate(key,k,y,u,age,pred,sharp,c_sharp,mask,ci)
        primary+=rec('pooled',scope,True)
        if k in ['stable','all','reference','overlap_stable']:
            for sid in SEEDS:seeds+=rec(sid,scope&(seed_ids==sid))
            for person in np.unique(u):users+=rec(person,scope&(u==person))
            if k=='stable':
                for label in range(6):actors+=rec(label+1,scope&(y==label))
            for label,subset in [('initial',age==0),('one',age==1),('2_to_3',(age>=2)&(age<4)),('4_to_15',(age>=4)&(age<16)),('16plus',age>=16)]:
                if (scope&subset).any():history+=rec(label,scope&subset)
assert not check['replay_mismatches']
write('pooled.csv',primary);write('subjects.csv',users);write('networks.csv',seeds);write('classes.csv',actors);write('history.csv',history);write('checks.csv',quality)
(H/'checks.json').write_text(json.dumps(check,indent=2))
print(check)
for r in primary:
    if r['scope']=='stable' or (r['scope'] in ['all','overlap_stable','reference','reference_later'] and r['mode'] in ['both','last']):
        print(r['scope'],r['mode'],r['n'],*[round(r[key],3) for key in ['change_pct','change_low','change_high','correct_pct','delta_pp','delta_low','delta_high','mf_protected_pct']],r['mf_changed_protected'])


