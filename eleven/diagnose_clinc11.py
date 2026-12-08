#!/usr/bin/env python3
"""Post-test diagnostic on validation only. Does not change frozen artifacts."""
import argparse, csv, json, collections, platform
from pathlib import Path
import run_clinc11 as r

EXPECTED_SNAPSHOT = 'b98c200ccd9054e0af85187a5e3f41999040734e10cab7a0e4767ae6e103d25a'

def diagnose(snap, rows, embedding):
    heads = {n:{k:(dict(w),b) for k,(w,b) in h.items()} for n,h in snap['heads'].items()}
    cr=[]; lr=[]; detail=[]
    for i,(text,label) in enumerate(rows,1):
        c=r.rank(heads['CHAR'],r.chars(text)); x=embedding(text)
        if len(x)!=snap['embedding_dimension']: raise ValueError('Embedding dimension mismatch')
        l=r.rank(heads['LFM'],x); cr.append(c);lr.append(l)
        detail.append({'text':text,'expected':label,'char_prediction':c[0][1],'lfm_prediction':l[0][1],'char_margin':r.margin(c),'char_scores':dict((k,v) for v,k in c),'lfm_scores':dict((k,v) for v,k in l)})
        if i%10==0: print(f'Validation {i}/{len(rows)}',flush=True)
    def counts(preds):
        return {'correct':sum(p==y for (_,y),p in zip(rows,preds)), 'false_activations':sum(y=='NONE' and p!='NONE' for (_,y),p in zip(rows,preds)), 'weighted_errors':r.loss(rows,preds)}
    char=counts([c[0][1] for c in cr]); lfm=counts([l[0][1] for l in lr]); grid=[]
    for i in range(101):
        t=i/100; use=[r.margin(c)<t for c in cr]; calls=sum(use)
        pred=[(l if u else c)[0][1] for c,l,u in zip(cr,lr,use)]
        grid.append({'threshold':t,'calls':calls,'eligible':calls<=len(rows)*.25,**counts(pred), 'corrected_char_errors':sum(c[0][1]!=y and p==y for (_,y),c,p in zip(rows,cr,pred)), 'introduced_char_errors':sum(c[0][1]==y and p!=y for (_,y),c,p in zip(rows,cr,pred))})
    best=min((g['weighted_errors'],g['calls'],g['threshold']) for g in grid if g['eligible'])
    recorded=snap['development_selection']; matched=best==(recorded['weighted_errors'],recorded['calls'],recorded['threshold'])
    return {'validation_count':len(rows),'CHAR':char,'LFM':lfm,'selected_replay':{'weighted_errors':best[0],'calls':best[1],'threshold':best[2]},'recorded_selection':recorded,'selection_matches':matched,'grid':grid,'validation_predictions':detail,'notes':'Post-test diagnostic, validation only; no frozen threshold changes; no test evaluation. Grid outside original budget is descriptive only.'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--url',default=None);a=parser.parse_args();p=Path(__file__).resolve().parent
    output=p/'clinc11_validation_diagnostic.json'
    if output.exists():raise FileExistsError(output)
    sf=p/'clinc11_snapshot.json';digest=r.sha(sf)
    if digest!=EXPECTED_SNAPSHOT:raise ValueError('Unexpected snapshot SHA-256; use the original frozen snapshot')
    snap=json.loads(sf.read_text());mf=json.loads((p/'dataset_manifest.json').read_text())
    if mf!=snap['manifest']:raise ValueError('Manifest mismatch')
    vf=p/'val.csv'
    if r.sha(vf)!=mf['splits']['val']:raise ValueError('Validation checksum mismatch')
    with vf.open(encoding='utf-8',newline='') as f: rows=[(x['text'],x['label']) for x in csv.DictReader(f)]
    if collections.Counter(y for _,y in rows)!=dict.fromkeys(r.LABELS,20):raise ValueError('Unexpected validation class counts')
    url=a.url or snap['environment']['embedding_url']
    result=diagnose(snap,rows,lambda t:r.embed(t,url))
    result.update({'snapshot_sha256':digest,'validation_sha256':r.sha(vf),'environment':{'python':platform.python_version(),'platform':platform.platform(),'embedding_url':url}})
    r.save(output,result)
    print('CHAR:',result['CHAR']);print('LFM:',result['LFM']);print('Replayed selection:',result['selected_replay']);print('Matches original selection:',result['selection_matches'])
    for d in result['validation_predictions']:
        if d['char_prediction']!=d['expected']:print('CHAR error:',d['text'],'| expected',d['expected'],'| LFM',d['lfm_prediction'],'| margin',round(d['char_margin'],6))
    print('Saved',output.name)
if __name__=='__main__':main()
