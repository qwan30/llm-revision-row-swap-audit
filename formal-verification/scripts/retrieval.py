from pathlib import Path
import csv,json,statistics
from collections import defaultdict
if not __debug__: raise RuntimeError
study=Path('.work/supp/study')
e=study/'evidence'
def read(path):return json.loads((e/path).read_bytes())
def queries(path):
    d=defaultdict(dict)
    for r in csv.DictReader((e/path).open()):
        group=d[r['dataset']]
        assert r['query_id'] not in group
        group[r['query_id']]=r
    return d
def means(data,columns):
    return [statistics.mean(float(a[k]) for a in data.values()) for k in columns]
q1=queries('query_scores_v2.csv')
q2=queries('v4_deconfounded/query_scores_v4.csv')
m1={r['dataset']:r for r in read('ir_summary_v2.json')['datasets']}
m2={r['dataset']:r for r in read('v4_deconfounded/ir_summary_v4.json')['subforums']}
m3={r['dataset']:r for r in read('v5_prospective/cases_v5.json')['ir_summary'].values()}
assert set(m1)==set(q1) and set(m2)==set(q2)
results={}
for j,name in enumerate(['retrieval-table','study2-ir-table','study3-ir-table'],1):
    meta=[m1,m2,m3][j-1]
    assert len(meta)==6
    prev=[]
    for i,line in enumerate((study/'paper/generated_v4'/(name+'.tex')).read_text().splitlines(),1):
        if i<5 or '&' not in line:continue
        ds,*cells=[x.strip().rstrip('\\').replace(',','') for x in line.split('&')]
        if ds=='Total / Macro':
            vals=[(sum if k<5 else statistics.mean)(col) for k,col in enumerate(zip(*prev))]
        else:
            r=meta[ds]
            if j==1:
                vals=[r['corpus_docs'],len(q1[ds]),r['dev_queries_scored'],r['qrels'],r['self_matches']+r['exact_text_clones_masked'],r['beir_table2_bm25']]+means(q1[ds],['BM25','BM25 + RM3','BM25 + TF-IDF'])
                if cells[2]=='sim.':assert not r['has_real_beir_dev'] and vals[2]==0
            else:
                pairs=[(m,s) for m in ('ndcg10','mrr10') for s in ('BM25','BM25 + RM3')]
                vals=[r['corpus_docs'],r['evaluated_queries']]
                if j==2:
                    assert len(q2[ds])==vals[1]
                    vals+=means(q2[ds],[s+'__'+m for m,s in pairs])
                else:vals+=[r['means_'+m][s] for m,s in pairs]
            prev.append(vals)
        assert len(cells)==len(vals)
        diffs=[k for k,(s,x) in enumerate(zip(cells,vals)) if s!='sim.' and abs(x-float(s))>(.000500000001 if '.' in s else 0)]
        results[f'legacy_paper/generated_v4/{name}.tex:{i}']=dict(dataset=ds,printed=cells,recomputed=vals,disagreements=diffs,scope='summary only' if j==3 else 'query means plus released metadata')
print(len(results),sum(map(len,q1.values())),sum(map(len,q2.values())))
Path('evidence/retrieval.json').write_text(json.dumps(results,indent=2))
bad=[v for v in results.values() if v['disagreements']]
print(bad)
assert not bad
