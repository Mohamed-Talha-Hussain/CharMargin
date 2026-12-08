#!/usr/bin/env python3
"""Verify saved data, test predictions and recorded validation replay; no model server needed."""
import csv, hashlib, importlib.util, json, math, random, collections, pathlib, sys
ROOT=pathlib.Path(__file__).resolve().parent
NAMES=('CHAR','LFM','CharMargin')
def same(a,b):
    if isinstance(a,dict): return isinstance(b,dict) and a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,(int,float)) and isinstance(b,(int,float)):return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)
    return a==b
def check(condition,message):
    if not condition:raise ValueError(message)
def run(d,p):
    root=ROOT/d;spec=importlib.util.spec_from_file_location(p,root/f'run_{p}.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
    m,splits=r.load_splits();src=json.loads((root/'data_full.json').read_text());check(r.sha(root/'data_full.json')==m['source_sha256'],'source hash')
    snap=root/f'{p}_snapshot.json';s=json.loads(snap.read_text());res=json.loads((root/f'{p}_results.json').read_text());check(r.sha(snap)==res['snapshot_sha256'],'snapshot hash');check(s['manifest']==m==res['manifest'],'manifest links');check(s['threshold']==res['threshold'],'threshold')
    seen=set()
    for split,n in [('train',100),('val',20),('test',30)]:
        rr=list(csv.DictReader((root/f'{split}.csv').open()));check(collections.Counter(a['label'] for a in rr)==dict.fromkeys(r.LABELS,n),'class balance')
        for a in rr:
            sp=a['source_split'];t,l=src[sp][int(a['source_index'])];check((t,l)==(a['text'],a['source_label']),'source row');check(sp in (split,'oos_'+split),'original split');expected=({'alarm':'ALARM','reminder_update':'TASK'}.get(l,'NONE') if d=='three' else l if l in r.LABELS else 'NONE');check(a['label']==expected,'mapping');seen.add(r.canon(t))
        check(sum(a['label']=='NONE' and a['source_split']=='oos_'+split for a in rr)==n//2,'OOS balance')
    if d=='eleven':
        exclusion=root/'excluded_prior_normalized.txt';ex=set(exclusion.read_text().splitlines());check(r.sha(exclusion)==m['excluded_prior_sha256'] and len(ex)==m['excluded_prior_count'],'exclusion manifest');check(not seen&ex,'prior overlap');sourcecanon={r.canon(t) for rr in src.values() for t,l in rr};check(ex<=sourcecanon,'exclusion contains non-CLINC text')
    rows=list(splits['test']);random.Random(2026).shuffle(rows);details=res['test'];check(rows==[(a['text'],a['expected']) for a in details],'test rows/order')
    heads={k:(dict(w),b) for k,(w,b) in s['heads']['CHAR'].items()};disagreements=0
    for a in details:
        c=r.rank(heads,r.chars(a['text']));route=int(r.margin(c)<s['threshold']);check(c[0][1]==a['CHAR']['prediction'],'CHAR replay');check(route==a['CharMargin']['embedding_calls'],'route replay');check(a['LFM']['embedding_calls']==1 and a['CHAR']['embedding_calls']==0,'baseline calls');check(route or a['CharMargin']['prediction']==a['CHAR']['prediction'],'no-route prediction');disagreements+=int(route and a['CharMargin']['prediction']!=a['LFM']['prediction'])
    for name in NAMES:
        calc=r.metrics(rows,[a[name]['prediction'] for a in details],[a[name]['latency_ms'] for a in details],sum(a[name]['embedding_calls'] for a in details));check(same(calc,res['results'][name]),'metrics '+name)
    for name in NAMES[:2]:
        b=sum(a['CharMargin']['prediction']==a['expected']!=a[name]['prediction'] for a in details);c=sum(a[name]['prediction']==a['expected']!=a['CharMargin']['prediction'] for a in details);n=b+c;pv=min(1,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n) if n else 1.;check(same(dict(charmargin_only_correct=b,baseline_only_correct=c,mcnemar_exact_p=pv),res['paired'][name]),'paired statistics')
    valfile=root/f'{p}_validation_diagnostic.json';vsummary='not available'
    if valfile.exists():
        v=json.loads(valfile.read_text());check(v['snapshot_sha256']==r.sha(snap) and v['validation_sha256']==m['splits']['val'],'diagnostic checksums');dr=v['validation_predictions'];vr=splits['val'];check(vr==[(a['text'],a['expected']) for a in dr],'validation rows')
        for a in dr:
            c=r.rank(heads,r.chars(a['text']));check(c[0][1]==a['char_prediction'] and same(r.margin(c),a['char_margin']),'validation CHAR replay');check(same(dict((k,v) for v,k in c),a['char_scores']),'validation CHAR scores');check(max(a['lfm_scores'],key=lambda k:(a['lfm_scores'][k],k))==a['lfm_prediction'],'validation saved LFM rank')
        def counts(preds):return dict(correct=sum(p==y for (_,y),p in zip(vr,preds)),false_activations=sum(y=='NONE' and p!='NONE' for (_,y),p in zip(vr,preds)),weighted_errors=r.loss(vr,preds))
        check(same(counts([a['char_prediction'] for a in dr]),v['CHAR']) and same(counts([a['lfm_prediction'] for a in dr]),v['LFM']),'validation metrics');grid=[]
        for i in range(101):
            t=i/100;use=[a['char_margin']<t for a in dr];p2=[a['lfm_prediction'] if u else a['char_prediction'] for a,u in zip(dr,use)];calls=sum(use);grid.append(dict(threshold=t,calls=calls,eligible=calls<=len(vr)*.25,**counts(p2),corrected_char_errors=sum(a['char_prediction']!=a['expected']==p for a,p in zip(dr,p2)),introduced_char_errors=sum(a['char_prediction']==a['expected']!=p for a,p in zip(dr,p2))))
        check(all(same(a,b) for a,b in zip(grid,v['grid'])) and len(v['grid'])==101,'validation grid');best=min((a['weighted_errors'],a['calls'],a['threshold']) for a in grid if a['eligible']);dev=s['development_selection'];check(best==(dev['weighted_errors'],dev['calls'],dev['threshold']),'validation selection');check(v['selection_matches'] is True and v['recorded_selection']==dev,'diagnostic linkage');vsummary='101 thresholds verified using saved scores; CHAR replayed; LFM scores not independently regenerated'
    print(f'{d}: hashes, source rows, splits, {len(rows)} CHAR predictions and routes, metrics and paired tests PASS. Routed predictions disagree with separately timed LFM on {disagreements} rows. Validation: {vsummary}.')
    return seen
if __name__=='__main__':
    a=run('three','clinc');b=run('eleven','clinc11');check(not a&b,'between-task overlap');print('Cross-task normalized exact separation PASS. No neural inference or retraining performed.')
