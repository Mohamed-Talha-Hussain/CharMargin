#!/usr/bin/env python3
import csv,json,random,re,hashlib,collections
from pathlib import Path
P=Path(__file__).resolve().parent
LABELS=['credit_limit', 'credit_limit_change', 'insurance', 'insurance_change', 'shopping_list', 'shopping_list_update', 'pto_request', 'pto_request_status', 'meeting_schedule', 'schedule_meeting']
SEED=20261209
canon=lambda t:' '.join(re.findall(r'\w+',t.lower()))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    source=P/'data_full.json'; d=json.loads(source.read_text()); rng=random.Random(SEED)
    excluded=set((P/'excluded_prior_normalized.txt').read_text().splitlines());seen=set(excluded);selected={}
    for split,n in [('test',30),('val',20),('train',100)]:
        rows=[]
        def add(t,label,orig,sp,i):
            z=canon(t)
            if not z or z in seen:return False
            seen.add(z);rows.append(dict(text=t,label=label,source_label=orig,source_split=sp,source_index=i));return True
        for label in LABELS:
            pool=[(i,t) for i,(t,l) in enumerate(d[split]) if l==label];rng.shuffle(pool)
            for i,t in pool:add(t,label,label,split,i)
        for pool,need in [([(t,l,'oos_'+split,i) for i,(t,l) in enumerate(d['oos_'+split])],n//2), ([(t,l,split,i) for i,(t,l) in enumerate(d[split]) if l not in LABELS],n-n//2)]:
            rng.shuffle(pool);got=0
            for t,l,sp,i in pool:
                if add(t,'NONE',l,sp,i):got+=1
                if got==need:break
            assert got==need,(split,got,need)
        counts=collections.Counter(r['label'] for r in rows)
        assert counts==dict.fromkeys(LABELS+['NONE'],n),(split,counts)
        rng.shuffle(rows);selected[split]=rows
    for split,rows in selected.items():
        with (P/f'{split}.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        print(split,len(rows),collections.Counter(r['label'] for r in rows))
    manifest={'version':'CharMargin-CLINC-11class','source_sha256':sha(source),'selection_seed':SEED,'splits':{s:sha(P/f'{s}.csv') for s in selected},'labels':LABELS+['NONE'],'selection_rule':'Five predefined related intent pairs: credit limit query/change, insurance query/change, shopping list query/update, PTO request/status, meeting schedule/scheduling. None is half source OOS, half uniformly sampled other supported intents. No model scores used. Earlier 3-class splits and candidate review texts excluded by normalized exact match from all splits. Original splits retained; test selected before validation and train.','excluded_prior_sha256':sha(P/'excluded_prior_normalized.txt'),'excluded_prior_count':len(excluded),'license':'CC BY 3.0 Unported (supplied file)','routing_budget':.25,'threshold_grid_step':.01,'selection_objective':'minimize number of errors plus false activations; ties by fewer neural calls then smaller threshold'}
    (P/'dataset_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
