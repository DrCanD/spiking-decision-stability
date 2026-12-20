"""Check distributed tables and Lean receipts without networks, trained models or experimental runs."""
from pathlib import Path
import sys, csv, json, statistics, hashlib
assert __debug__, "Do not disable assertions"
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
data=root/'source_data'
proofs=root/'proofs'
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tab(name):
    with (data/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def info(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def keep(rows,**where):
    return [r for r in rows if all(str(val)==r[key] for key,val in where.items())]
def one(rows,**where):
    found=keep(rows,**where)
    assert len(found)==1,(where,len(found))
    return found[0]
def total(rows,key):return sum(int(row[key]) for row in rows)
for d in (proofs,data):
    for line in (d/'checksums.sha256').read_text(encoding='utf8').splitlines():
        code,name=line.split('  ',1)
        assert h(d/name)==code,name
for name,expected in info(proofs/'core.json')['sha256'].items():
    assert h(proofs/name)==expected,name
print('Checksums and core Lean receipts agree.')
a=tab('speech_cases')
assert len(a)==69778 and len({(x['dataset'],x['seed'],x['id']) for x in a})==len(a)
for r in tab('phase_summary'):
    if r['subset']!='all' or r['seed']=='pooled':continue
    c=keep(a,dataset=r['model'][:3],seed=r['seed'])
    assert len(c)==int(r['n']) and total(c,'robust_mf')==int(r['robust'])
    assert sum(x['center']!=x['mf'] for x in c)==int(r['center_changed'])
print('Speech panel',len(a),'network-recording pairs.')
for label in ['ssc','shd']:
    by=tab(label+'_carry_orders')
    pooled=tab(label+'_carry_pooled')
    for level in ['last','all']:
        for order in ['mixed','speaker']:
            rows=keep(by,order=order,level=level)
            r=one(pooled,scope='all',mode=level+'_'+order)
            assert len(rows)==9
            assert total(rows,'exposures')==int(r['n'])
            assert total(rows,'changed_from_center')==int(r['vs_center'])
            assert total(rows,'changed_inside_certificate')==int(r['certified_diff'])
c=one(tab('ssc_history_nested'),seed='pooled',reference='center',K=64)
assert int(c['certified'])+int(c['witness'])+int(c['unresolved'])==int(c['n'])
assert int(c['matched_any_flip'])+int(c['witness_without_raw_flip'])==int(c['witness'])
print('SSC family at 64 predecessors',c['certified'],'of',c['n'])
u=one(tab('hapt_usage'),group='stable')
assert abs((int(u['last_correct'])-int(u['both_correct']))*100/int(u['n'])-float(u['accuracy_delta_pp']))<1e-8
print('HAPT, reset first layer versus neither (percentage points)',round(float(u['accuracy_delta_pp']),3))
q=one(tab('hapt_equal_budget_posthoc'),scope='stable',group='pooled')
assert q['reset_first_correct']==u['last_correct'] and q['scored']==u['n']
assert abs((int(q['reset_first_correct'])-int(q['reset_last_correct']))*100/int(q['scored'])-float(q['gain_pp']))<1e-8
print('HAPT, reset first layer versus last, post hoc (percentage points)',round(float(q['gain_pp']),3))
r=info(data/'kv260_physical.json')
assert sum(x['n'] for x in r['groups'])==r['total']['transactions']
for row in tab('kv260_five_acht'):
    assert int(row['score_5'])-int(row['score_18'])==int(row['five_minus_acht'])
    assert max(range(20),key=lambda j:int(row['score_'+str(j)]))==int(row['decision'])
groups=tab('kv260_physical_groups')
changes=tab('kv260_physical_changes')
assert len(groups)==len(r['groups'])==r['total']['groups']
for g in r['groups']:
    row=one(groups,name=g['name'])
    delta=keep(changes,group=g['name'])
    assert len(delta)==int(row['changed'])==g['changed']
    assert all(x['center']!=x['winner'] for x in delta)
    assert sum(g[k] for k in ('right_to_wrong','wrong_to_right','wrong_to_other'))==g['changed']
    assert g['correct']==g['center_correct']-g['right_to_wrong']+g['wrong_to_right']
assert len(changes)==total(groups,'changed')
changed={mode:{x['recording'] for x in keep(changes,group=mode)}
         for mode in ('free_count','fixed_count')}
n=one(groups,name='center')['n']
for mode,ids in changed.items():
    row=one(groups,name=mode)
    assert row['n']==n and len(ids)==int(row['changed'])
assert changed['fixed_count']<=changed['free_count']
print('KV260 changes among',n,'recordings, fixed',len(changed['fixed_count']),
      'unrestricted',len(changed['free_count']))
assert statistics.median(int(x['minimum_counters']) for x in tab('d28_minimum_counters'))==47
for device in ['pc','a100']:
    for x in tab('cifar_'+device+'_coverage'):
        assert int(x['correct_certified'])+int(x['wrong_certified'])==int(x['certified'])
for m in ['tf','fp']:
    cases=tab('box_'+m+'_cases')
    u=info(data/('box_'+m+'_audit.json'))
    assert len(cases)==u['n'] and total(cases,'certified')==u['exact_preserved']
    assert sum(int(x['actual_predecessors_changed'])>0 for x in cases)==u['real_witnesses']
    print('Raw box',m,u['exact_preserved'],'of',u['n'])
for x in tab('box_groups_trials'):
    assert int(x['table_differences'])==0
for k,a,b in [(0,1494,1114),(1,1400,1062),(4,1313,1010),(16,1244,963),(64,1169,921)]:
    t=one(tab('ssc_history_nested'),seed='pooled',reference='center',K=k)
    assert int(t['matched_preserved'])==a and int(t['center_union_certified'])==b
    assert a>=b and int(t['n'])==1494
assert (1494-a,a-b,b)==(325,248,921)
print('Nested speech panel with reset',1494-a,a-b,b)
print('All tabular checks passed.')
