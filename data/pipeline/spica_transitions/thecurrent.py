"""Ingest 89.3 The Current historical playlists and resolve recording MBIDs."""
from __future__ import annotations
import re, zlib
from pathlib import Path
import polars as pl

ROOT=Path(__file__).resolve().parent.parent.parent.parent
RAW=ROOT/'data/raw/thecurrent'
OUT=ROOT/'data/thecurrent'
MB=ROOT/'data/mb/mb_tracks.parquet'
HL=ROOT/'data/ab/highlevel_full.parquet'
RG=ROOT/'data/mb/release_group_tracks.parquet'

def norm(s): return re.sub(r'[^a-z0-9]+',' ',(s or '').lower()).strip()
def key_for(song_id, artist, title): return f'thecurrent:{song_id}' if song_id else f'thecurrent:{zlib.crc32((norm(artist)+"|"+norm(title)).encode())}'

def load_mb():
    m=pl.read_parquet(MB,columns=['release_gid','mbid','title','artist'])
    m=m.with_columns([pl.col('artist').map_elements(norm,return_dtype=pl.Utf8).alias('a'),
                      pl.col('title').map_elements(norm,return_dtype=pl.Utf8).alias('t')])
    by_album={}; by_at={}
    for r in m.select(['release_gid','t','mbid']).iter_rows(named=True):
        if r['release_gid'] and r['t']: by_album.setdefault((r['release_gid'],r['t']),r['mbid'])
    for r in m.select(['a','t','mbid']).iter_rows(named=True):
        if r['a'] and r['t']: by_at.setdefault((r['a'],r['t']),r['mbid'])
    by_rg={}
    if RG.exists():
        g=pl.read_parquet(RG,columns=['release_group_gid','title','mbid'])
        for r in g.iter_rows(named=True):
            if r['release_group_gid'] and r['title']: by_rg.setdefault((r['release_group_gid'],norm(r['title'])),r['mbid'])
    return by_album,by_at,by_rg

def resolve(row, by_album, by_at, by_rg):
    k=(row['album_mbid'],norm(row['title']))
    if row['album_mbid'] and k in by_rg: return by_rg[k]
    if row['album_mbid'] and k in by_album: return by_album[k]
    return by_at.get((norm(row['artist']),norm(row['title'])))

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    files=sorted(RAW.glob('20??.csv'))
    print('files',len(files),flush=True)
    df=pl.concat([pl.read_csv(f,infer_schema_length=10000) for f in files],how='diagonal_relaxed')
    df=df.with_columns(pl.col('played_at').str.strptime(pl.Datetime,'%Y-%m-%dT%H:%M:%S%.f%z',strict=False).alias('ts'))
    df=df.filter(pl.col('ts').is_not_null() & pl.col('artist').is_not_null() & pl.col('title').is_not_null())
    print('plays',df.height,flush=True)
    by_album,by_at,by_rg=load_mb()
    u=df.unique('song_id',keep='first')
    rows=[]
    for r in u.iter_rows(named=True):
        rows.append({'song_id':r['song_id'],'artist':r['artist'],'title':r['title'],'album':r['album'],
                     'year':r.get('year'),'album_mbid':r['album_mbid'],'mbid':resolve(r,by_album,by_at,by_rg)})
    tk=pl.DataFrame(rows,infer_schema_length=None).with_columns(pl.struct(['song_id','artist','title']).map_elements(
        lambda r:key_for(r['song_id'],r['artist'],r['title']),return_dtype=pl.Utf8).alias('id'))
    print('unique tracks',tk.height,'with mbid',tk.filter(pl.col('mbid').is_not_null() & (pl.col('mbid')!='')).height,flush=True)
    # sequences split at >15 min gaps
    d=df.with_columns(pl.struct(['song_id','artist','title']).map_elements(
        lambda r:key_for(r['song_id'],r['artist'],r['title']),return_dtype=pl.Utf8).alias('id')).sort('ts')
    d=d.with_columns((pl.col('ts').diff().dt.total_seconds()>900).fill_null(True).cum_sum().alias('run'))
    d=d.with_columns((pl.col('run')*1000000+pl.int_range(pl.len())).alias('_row'))
    trans=[]
    for run_rows in d.partition_by('run',maintain_order=True):
        if len(run_rows)<2: continue
        for i in range(1,len(run_rows)):
            a=run_rows.row(i-1,named=True); b=run_rows.row(i,named=True)
            trans.append({'source':'thecurrent','sequence_id':f"thecurrent:{b['run']}",'position':i,
                          'prev_id':a['id'],'next_id':b['id'],'same_artist':norm(a['artist'])==norm(b['artist']),
                          'split':('test' if b['ts'].year>=2023 else ('val' if b['ts'].year==2022 else 'train'))})
    tr=pl.DataFrame(trans,infer_schema_length=None)
    print('transitions',tr.height,flush=True)
    tk=tk.with_columns([pl.col('artist').alias('artist'),pl.col('title').alias('title')]).select(['id','artist','title','album','year','album_mbid','mbid'])
    tr.write_parquet(OUT/'transitions.parquet'); tk.write_parquet(OUT/'tracks.parquet')
    print(tr.group_by(['split']).agg(pl.len().alias('n')).sort('split'),flush=True)
    hl=set(pl.read_parquet(HL)['mbid'].to_list())
    t2=tk.filter(pl.col('mbid').is_in(list(hl)))
    print('tracks with AB highlevel',t2.height,'of',tk.height,flush=True)
    tr2=tr.filter(pl.col('prev_id').is_in(set(t2['id'])) & pl.col('next_id').is_in(set(t2['id'])))
    print('transitions with AB both sides',tr2.height,flush=True)
if __name__=='__main__': run()
