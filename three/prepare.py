import csv,json,random,re,hashlib
from pathlib import Path
from collections import Counter
P=Path(__file__).resolve().parent
source=P/'data_full.json'
d=json.loads(source.read_text())
def canon(t): return ' '.join(re.findall(r'\w+',t.lower()))
rng=random.Random(20261208)
seen=set(); selected={}
neg_labels={'timer','reminder','spending_history','todo_list','calendar','cancel','transactions','time'}
for split,n in [('test',30),('val',20),('train',100)]:
    rows=[]
    def add(t,l,orig,sp,i):
        key=canon(t)
        if not key or key in seen:return False
        seen.add(key); rows.append(dict(text=t,label=l,source_label=orig,source_split=sp,source_index=i));return True
    for orig,label in [('alarm','ALARM'),('reminder_update','TASK')]:
        for i,(t,l) in enumerate(d[split]):
            if l==orig: add(t,label,l,split,i)
    for pool,need in [( [(t,l,'oos_'+split,i) for i,(t,l) in enumerate(d['oos_'+split])],n//2), ([(t,l,split,i) for i,(t,l) in enumerate(d[split]) if l in neg_labels],n-n//2)]:
        rng.shuffle(pool); got=0
        for t,l,sp,i in pool:
            if add(t,'NONE',l,sp,i):got+=1
            if got==need:break
        assert got==need
    assert Counter(r['label'] for r in rows)==dict.fromkeys(['ALARM','TASK','NONE'],n)
    rng.shuffle(rows);selected[split]=rows
for split,rows in selected.items():
    with (P/f'{split}.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(split,Counter(r['label'] for r in rows))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(P/'dataset_manifest.json').write_text(json.dumps({'source_sha256':sha(source),'selection_seed':20261208,'splits':{s:sha(P/f'{s}.csv') for s in selected},'labels':{'ALARM':'CLINC150 alarm: set an alarm, not exclusively wake-up','TASK':'CLINC150 reminder_update: create or update a reminder, not all pending tasks','NONE':'sampled other intents and original out-of-scope'},'negative_source_labels':sorted(neg_labels)},indent=2))
