#!/usr/bin/env python3
"""Eleven-label CharMargin extension. Standard-library only. No actions executed."""
import argparse,csv,hashlib,json,math,random,re,statistics,time,urllib.request,collections,platform
from pathlib import Path
P=Path(__file__).resolve().parent
LABELS=('credit_limit', 'credit_limit_change', 'insurance', 'insurance_change', 'shopping_list', 'shopping_list_update', 'pto_request', 'pto_request_status', 'meeting_schedule', 'schedule_meeting', 'NONE')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canon(s):return ' '.join(re.findall(r'\w+',s.lower()))
def norm(v):
    n=math.sqrt(sum(x*x for x in v.values()));return {k:x/n for k,x in v.items()} if n else {}
def chars(s):
    s=' '+canon(s)+' ';return norm(collections.Counter(s[i:i+n] for n in (3,4,5) for i in range(len(s)-n+1)))
def dot(a,b):
    if len(a)>len(b):a,b=b,a
    return sum(v*b.get(k,0.) for k,v in a.items())
def sigmoid(z):return 1/(1+math.exp(-max(-60,min(60,z))))
def embed(s,url):
    req=urllib.request.Request(url,data=json.dumps({'input':s}).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=90) as res:v=json.load(res)['data'][0]['embedding']
    if not isinstance(v,list) or not v or not all(math.isfinite(x) for x in v):raise ValueError('Invalid embedding')
    return norm(dict(enumerate(v)))
def logistic(rows,features,label):
    rr=[(s,y==label) for s,y in rows];n=collections.Counter(y for _,y in rr);w=collections.defaultdict(float);b=0.
    for _ in range(130):
        g=collections.defaultdict(float);gb=0.
        for s,y in rr:
            x=features[s];e=(sigmoid(dot(x,w)+b)-y)/(2*n[y]);gb+=e
            for k,v in x.items():g[k]+=e*v
        for k in sorted(w.keys()|g.keys()):w[k]-=.8*(g[k]+.01*w[k])
        b-=.8*gb
    return dict(w),b
def rank(heads,x):return sorted(((sigmoid(dot(w,x)+b),k) for k,(w,b) in heads.items()),reverse=True)
def margin(r):return r[0][0]-r[1][0]
def loss(rows,preds):return sum((p!=y)+(y=='NONE' and p!='NONE') for (_,y),p in zip(rows,preds))
def metrics(rows,preds,times,calls):
    per={}
    for k in LABELS:
        tp=sum(y==p==k for (_,y),p in zip(rows,preds));n=sum(y==k for _,y in rows);pn=preds.count(k);pr=tp/pn if pn else 0;rc=tp/n if n else 0
        per[k]={'support':n,'precision':pr,'recall':rc,'f1':2*pr*rc/(pr+rc) if pr+rc else 0}
    none=sum(y=='NONE' for _,y in rows);false=sum(y=='NONE' and p!='NONE' for (_,y),p in zip(rows,preds))
    return dict(correct=sum(y==p for (_,y),p in zip(rows,preds)),accuracy=sum(y==p for (_,y),p in zip(rows,preds))/len(rows),macro_f1=statistics.mean(v['f1'] for v in per.values()),false_activations=false,none_count=none,false_activation_rate=false/none,mean_ms=statistics.mean(times),median_ms=statistics.median(times),p95_ms=sorted(times)[math.ceil(.95*len(times))-1],embedding_calls=calls,per_class=per,confusion_matrix={y:{p:sum(t==y and v==p for (_,t),v in zip(rows,preds)) for p in LABELS} for y in LABELS})
def save(path,obj):
    with path.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def load_splits():
    m=json.loads((P/'dataset_manifest.json').read_text());seen=set();out={}
    for s in ('train','val','test'):
        file=P/f'{s}.csv'
        if sha(file)!=m['splits'][s]:raise ValueError('Dataset hash mismatch: '+s)
        with file.open(encoding='utf-8',newline='') as f:rows=[(r['text'],r['label']) for r in csv.DictReader(f)]
        if set(y for _,y in rows)!=set(LABELS):raise ValueError('Wrong labels')
        for t,y in rows:
            z=canon(t)
            if not z or z in seen:raise ValueError('Duplicate or overlap')
            seen.add(z)
        out[s]=rows
    return m,out
def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['train','test']);p.add_argument('--url',default='http://127.0.0.1:8081/v1/embeddings');p.add_argument('--snapshot',default='clinc11_snapshot.json');p.add_argument('--output',default='clinc11_results.json');a=p.parse_args()
    manifest,splits=load_splits();snapfile=P/a.snapshot;resultfile=P/a.output
    if a.phase=='train' and snapfile.exists():raise FileExistsError(snapfile)
    if a.phase=='test' and resultfile.exists():raise FileExistsError(resultfile)
    warm=embed('warm-up',a.url);dim=len(warm)
    if dim!=1024:raise ValueError(f'Expected 1024-dimensional LFM embeddings, got {dim}; check server model')
    def emb(s):
        x=embed(s,a.url)
        if len(x)!=dim:raise ValueError('Embedding dimension changed')
        return x
    fns={'CHAR':chars,'LFM':emb}
    if a.phase=='train':
        heads={};train=splits['train'];val=splits['val']
        for name,fn in fns.items():
            print('Extracting '+name+' training features',flush=True);features={}
            for i,(s,y) in enumerate(train,1):
                features[s]=fn(s)
                if i%50==0:print(f'{name} {i}/{len(train)}',flush=True)
            heads[name]={}
            for k in LABELS:
                print('Training '+name+' '+k,flush=True);heads[name][k]=logistic(train,features,k)
        rankings={name:[rank(heads[name],fn(s)) for s,y in val] for name,fn in fns.items()}
        candidates=[]
        for i in range(101):
            t=i/100;use=[margin(r)<t for r in rankings['CHAR']];calls=sum(use)
            if calls>len(val)*.25:continue
            preds=[(l if u else c)[0][1] for c,l,u in zip(rankings['CHAR'],rankings['LFM'],use)]
            candidates.append((loss(val,preds),calls,t))
        best=min(candidates);t=best[2]
        snap=dict(version='CharMargin-CLINC-11class',labels=LABELS,threshold=t,embedding_dimension=dim,manifest=manifest,development_selection={'weighted_errors':best[0],'calls':best[1],'threshold':t,'grid_step':.01,'routing_budget':.25},heads={n:{k:[list(w.items()),b] for k,(w,b) in h.items()} for n,h in heads.items()},environment={'python':platform.python_version(),'platform':platform.platform(),'embedding_url':a.url})
        save(snapfile,snap);print(f'Frozen threshold {t:.2f}; development calls {best[1]}/{len(val)}; saved {snapfile.name}',flush=True);return
    snap=json.loads(snapfile.read_text())
    if snap['manifest']!=manifest or snap['labels']!=list(LABELS) or snap['embedding_dimension']!=dim:raise ValueError('Snapshot mismatch')
    heads={n:{k:(dict(w),b) for k,(w,b) in h.items()} for n,h in snap['heads'].items()};threshold=snap['threshold'];rows=list(splits['test']);random.Random(2026).shuffle(rows)
    names=['CHAR','LFM','CharMargin'];preds={n:[] for n in names};times={n:[] for n in names};calls=dict.fromkeys(names,0);details=[]
    def infer(name,s):
        if name=='LFM':return rank(heads['LFM'],emb(s))[0][1],1
        r=rank(heads['CHAR'],chars(s))
        if name=='CharMargin' and margin(r)<threshold:return rank(heads['LFM'],emb(s))[0][1],1
        return r[0][1],0
    for i,(s,y) in enumerate(rows):
        row={'text':s,'expected':y}
        for name in names[i%3:]+names[:i%3]:
            start=time.perf_counter();pred,c=infer(name,s);ms=(time.perf_counter()-start)*1000
            preds[name].append(pred);times[name].append(ms);calls[name]+=c;row[name]={'prediction':pred,'latency_ms':ms,'embedding_calls':c}
        details.append(row)
        if (i+1)%10==0:print(f'{i+1}/{len(rows)}',flush=True)
    results={n:metrics(rows,preds[n],times[n],calls[n]) for n in names};paired={}
    for n in names[:2]:
        b=sum(j==y and k!=y for (_,y),j,k in zip(rows,preds['CharMargin'],preds[n]));c=sum(j!=y and k==y for (_,y),j,k in zip(rows,preds['CharMargin'],preds[n]));d=b+c
        paired[n]={'charmargin_only_correct':b,'baseline_only_correct':c,'mcnemar_exact_p':min(1,2*sum(math.comb(d,i) for i in range(min(b,c)+1))/2**d) if d else 1.}
    save(resultfile,{'version':snap['version'],'threshold':threshold,'snapshot_sha256':sha(snapfile),'manifest':manifest,'results':results,'paired':paired,'test':details,'environment':{'python':platform.python_version(),'platform':platform.platform(),'embedding_url':a.url},'notes':'No test tuning or retraining. Client latency includes local HTTP. One run. Server model identity must be recorded separately.'})
    for n,m in results.items():print(f'{n}: accuracy {m["accuracy"]:.1%}; F1 {m["macro_f1"]:.3f}; false {m["false_activations"]}/{m["none_count"]}; mean {m["mean_ms"]:.2f} ms; calls {m["embedding_calls"]}',flush=True)
    print('Saved '+resultfile.name)
if __name__=='__main__':main()
