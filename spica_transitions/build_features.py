"""Rebuild the transition dataset on AB high-level feature coverage.

Only tracks with MBID + high-level features survive; sequences split at gaps.
"""
from __future__ import annotations
import json, sqlite3
from collections import defaultdict
from pathlib import Path
import polars as pl

ROOT=Path(__file__).resolve().parent.parent
SRC=ROOT/'data/final_v2'; OUT=ROOT/'data/final_features'

def load_highlevel():
    c=sqlite3.connect(f'file:{ROOT/"data/ab/highlevel_cache.sqlite"}?mode=ro',uri=True)
    rows=c.execute("select mbid,payload from highlevel where payload!=''").fetchall()
    if not rows: return [],{}
    sample=json.loads(rows[0][1])['highlevel']
    classes=[(clf,cls) for clf,obj in sample.items() for cls in (obj.get('all') or {})]
    cols=[f'hl_{c}_{k}' for c,k in classes]
    f={}
    for mbid,payload in rows:
        hl=json.loads(payload).get('highlevel') or {}
        v=[]
        for c,k in classes:
            p=(hl.get(c) or {}).get('all') or {}
            v.append(p.get(k))
        f[mbid]=(cols,v)
    return cols,f

def run():
    tr=pl.read_parquet(SRC/'transitions.parquet'); tk=pl.read_parquet(SRC/'tracks.parquet')
    tmap={r['id']:r for r in tk.iter_rows(named=True)}
    cols,hl=load_highlevel()
    print('highlevel MBIDs',len(hl),'features',len(cols))
    byseq=defaultdict(list)
    for r in tr.iter_rows(named=True): byseq[(r['source'],r['sequence_id'])].append(r)
    out=[]; used=set()
    for (source,seq),rows in byseq.items():
        if source not in ('kexp','deezer'):
            continue
        rows.sort(key=lambda x:x['position'])
        ids=[rows[0]['prev_id']]+[r['next_id'] for r in rows]
        run=[]; run_no=0
        def flush():
            nonlocal run_no
            if len(run)<2: return
            run_no+=1
            sid=f'{seq}:{run_no}'
            split=rows[0]['split']
            for i in range(1,len(run)):
                a,b=run[i-1],run[i]
                out.append({'source':source,'sequence_id':sid,'position':i,'prev_id':a,'next_id':b,
                            'same_artist':tmap[a]['artist'].strip().lower()==tmap[b]['artist'].strip().lower(),
                            'split':split})
                used.add(a); used.add(b)
        for tid in ids:
            m=tmap.get(tid); ok=bool(m and m['mbid'] and m['mbid'] in hl)
            if not ok:
                flush(); run=[]; continue
            run.append(tid)
        flush()
    tr2=pl.DataFrame(out,infer_schema_length=None).sort(['source','sequence_id','position'])
    # chain check
    c=tr2.with_columns(pl.col('prev_id').shift(-1).over('sequence_id').alias('_np'),
                       pl.col('position').shift(-1).over('sequence_id').alias('_npos'))
    bad=c.filter((pl.col('_np').is_not_null() & (pl.col('_np')!=pl.col('next_id'))) |
                 (pl.col('_npos').is_not_null() & (pl.col('_npos')!=pl.col('position')+1)))
    print('chain violations',bad.height)
    if bad.height:
        tr2=tr2.join(bad.select('sequence_id').unique(),on='sequence_id',how='anti')
    rows=[]
    for tid in used:
        m=tmap[tid]; cols_v,vals=hl[m['mbid']]
        d={'id':tid,'source':m['source'],'artist':m['artist'],'title':m['title'],'album':m['album'],
           'year':m['year'],'mbid':m['mbid']}
        d.update(dict(zip(cols_v,vals)))
        rows.append(d)
    tk2=pl.DataFrame(rows,infer_schema_length=None)
    OUT.mkdir(parents=True,exist_ok=True); tr2.write_parquet(OUT/'transitions.parquet'); tk2.write_parquet(OUT/'tracks.parquet')
    print('transitions',tr2.height,'tracks',tk2.height)
    print(tr2.group_by('source').agg(pl.len().alias('n')).sort('source'))
    print(tr2.group_by('split').agg(pl.len().alias('n')).sort('split'))
    print(tk2.group_by('source').agg(pl.len().alias('n')).sort('source'))

if __name__=='__main__': run()
