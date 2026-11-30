"""Source-keyed transition dataset: no MBID requirement."""
from __future__ import annotations
import json, re, sqlite3, zlib
from collections import defaultdict
from pathlib import Path
import polars as pl

ROOT=Path(__file__).resolve().parent.parent.parent.parent
OUT=ROOT/'data/final_v2'
def k(s): return re.sub(r'[^a-z0-9]+',' ',(s or '').lower()).strip()
def split_hash(v): 
    h=zlib.crc32(str(v).encode())%10
    return 'train' if h<8 else ('val' if h==8 else 'test')

# genre maps
rg={r['mbid']:(r['genres'] or []) for r in pl.read_parquet(ROOT/'data/mb/recording_genres_full.parquet').iter_rows(named=True)}
ag=pl.read_parquet(ROOT/'data/mb/artist_genres_alias_full.parquet')
canon=pl.read_parquet(ROOT/'data/mb/artist_genres_full.parquet')
by_mbid={}
for r in canon.iter_rows(named=True): by_mbid.setdefault(r['mbid'],r['genres'] or [])
for r in ag.iter_rows(named=True): by_mbid.setdefault(r['mbid'],r['genres'] or [])
by_name={}; by_votes={}
for r in canon.iter_rows(named=True):
    key=k(r['artist']); votes=float(r.get('votes') or 0)
    if key not in by_name or votes>by_votes.get(key,-1): by_name[key]=r['genres'] or []; by_votes[key]=votes
for r in ag.iter_rows(named=True):
    key=k(r['artist']); votes=float(r.get('votes') or 0)
    if key not in by_name or votes>by_votes.get(key,-1): by_name[key]=r['genres'] or []; by_votes[key]=votes
PAT=re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}')

def genres_for(artist=None, mbid=None, artist_ids=None, source=None):
    gs=[]; how='unknown'
    if mbid and mbid in rg: gs=rg[mbid]; how='recording_mbid'
    if not gs and artist_ids:
        for a in PAT.findall(artist_ids or ''):
            if a in by_mbid: gs+=by_mbid[a]; how='artist_mbid'
    if not gs:
        gs=by_name.get(k(artist),[]); how='artist_name' if gs else how
    return list(dict.fromkeys(gs))[:8], how

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    tracks={}; trans=[]; meta={}
    # KEXP
    c=sqlite3.connect(f'file:{ROOT/"data/kexp.sqlite"}?mode=ro',uri=True); c.row_factory=sqlite3.Row
    rows=c.execute("select id,airdate,airdate_ts,show_id,song,artist,album,recording_id,release_date,artist_ids from plays where is_music=1 and song is not null and artist is not null order by show_id,airdate_ts").fetchall()
    seq=[]; last_show=None; last_ts=None; run_no=0
    def flush_kexp(run,run_no):
        if len(run)<2: return
        seqid=f'kexp:{run[0]["show_id"]}:{run_no}'
        for i in range(1,len(run)):
            a,b=run[i-1],run[i]
            trans.append({'source':'kexp','sequence_id':seqid,'position':i,'prev_id':a['_key'],'next_id':b['_key'],'same_artist':k(a['artist'])==k(b['artist']),'split':b['_split']})
    for r in rows:
        if r['show_id']!=last_show or (last_ts and r['airdate_ts']-last_ts>900):
            flush_kexp(seq,run_no); run_no+=1; seq=[]
        key=f"kexp:{r['recording_id']}" if r['recording_id'] else f"kexp:play:{r['id']}"
        yr=int(r['release_date'][:4]) if (r['release_date'] or '')[:4].isdigit() else None
        sp='test' if yr and yr>=2025 else ('val' if yr==2024 else 'train')
        gs,how=genres_for(r['artist'],r['recording_id'],r['artist_ids'])
        tracks[key]={'id':key,'source':'kexp','artist':r['artist'],'title':r['song'],'album':r['album'],'year':yr,'mbid':r['recording_id'],'isrc':None,'genres':gs,'genre_source':how}
        seq.append({'_key':key,'artist':r['artist'],'_split':sp,'airdate_ts':r['airdate_ts'],'show_id':r['show_id']})
        last_show,last_ts=r['show_id'],r['airdate_ts']
    flush_kexp(seq,run_no)
    # corpus
    c=sqlite3.connect(f'file:{ROOT/"data/corpus.sqlite"}?mode=ro',uri=True); c.row_factory=sqlite3.Row
    rows=c.execute("select pt.playlist_id,pt.position,pt.source_track_id,pt.isrc,pt.mbid,pt.artist,pt.title,pt.album,pt.duration,p.source,p.meta from playlist_tracks pt join playlists p on p.id=pt.playlist_id where p.source != 'mb' order by pt.playlist_id,pt.position").fetchall()
    bypl=defaultdict(list)
    for r in rows: bypl[r['playlist_id']].append(r)
    for pid,items in bypl.items():
        src=items[0]['source']; seqid=f'{src}:{pid}'; sp=split_hash(pid); run=[]
        for r in items:
            if not r['artist'] or not r['title']:
                if len(run)>=2: pass
                run=[]; continue
            keyid=r['source_track_id'] or r['isrc'] or r['mbid'] or f"{pid}:{r['position']}"
            key=f'{src}:{keyid}'
            gs,how=genres_for(r['artist'],r['mbid'],None)
            tracks.setdefault(key,{'id':key,'source':src,'artist':r['artist'],'title':r['title'],'album':r['album'],'year':None,'mbid':r['mbid'],'isrc':r['isrc'],'genres':gs,'genre_source':how})
            run.append({'_key':key,'artist':r['artist']})
        for i in range(1,len(run)):
            a,b=run[i-1],run[i]
            trans.append({'source':src,'sequence_id':seqid,'position':i,'prev_id':a['_key'],'next_id':b['_key'],'same_artist':k(a['artist'])==k(b['artist']),'split':sp})
    tr=pl.DataFrame(trans, infer_schema_length=None); tk=pl.DataFrame(list(tracks.values()), infer_schema_length=None)
    # validate chain
    tr=tr.sort(['source','sequence_id','position'])
    chk=tr.with_columns(pl.col('prev_id').shift(-1).over('sequence_id').alias('_np'))
    bad=chk.filter(pl.col('_np').is_not_null() & (pl.col('_np')!=pl.col('next_id')))
    print('chain violations',bad.height)
    if bad.height: tr=tr.join(bad.select('sequence_id').unique(),on='sequence_id',how='anti')
    tr.write_parquet(OUT/'transitions.parquet'); tk.write_parquet(OUT/'tracks.parquet')
    print('transitions',tr.height); print(tr.group_by('source').agg(pl.len().alias('n')).sort('source'))
    print('tracks',tk.height); print(tk.group_by('source').agg(pl.len().alias('n'),(pl.col('genres').list.len()>0).sum().alias('genre')).sort('source'))
    print(tr.group_by(['source','split']).agg(pl.len().alias('n')).sort(['source','split']))

if __name__ == "__main__":
    run()
