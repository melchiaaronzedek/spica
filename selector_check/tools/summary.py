import json
tot=0
for f in ['taint_faiss','taint_l2_plain','taint_l2','taint_merge_ip','taint_merge_l2']:
    d=json.load(open('out/'+f+'.json')); ks=d['kernels']; k2=[k for k in ks if 'ELi1ELi1E' not in k['kernel']]
    c={}
    for k in k2:
        for a,b in k['counts'].items(): c[a]=c.get(a,0)+b
    print(f,len(ks),'K>=2:',len(k2),'viol',sum(k['n_violations']>0 for k in k2),'odep',sum(k['n_outcome_dependent']>0 for k in k2),'ins',sum(k['instructions'] for k in k2),c)
    if f!='taint_l2_plain': print('   barriers',sorted({k['counts'].get('bar.sync') for k in k2}))
for f in ['mut_faiss','mut_l2','mut_merge_ip','mut_merge_l2']:
    d=json.load(open('out/'+f+'.json')); r=[x for x in d['rows'] if 'ELi1ELi1E' not in x['kernel'] and x['mutant']!='M0' ]
    a=[x for x in r if x['applicable']]
    print(f,'| planted, K>=2:',len(a),'caught',sum(x['detected'] for x in a),'kernels',len({x['kernel'] for x in r}),'n/a',[(x['kernel'][:50],x['mutant']) for x in r if not x['applicable']][:5],{m:sum(x['mutant']==m and x['detected'] for x in a) for m in ['M1','M2','M3','M4','M5','M6']})
