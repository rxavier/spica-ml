"""Source-keyed genre attachment, independent of MBID availability.

Precedence: recording MBID -> artist MBID -> artist name -> source/show genre -> unknown.
"""
from __future__ import annotations
import json, re, sqlite3
from pathlib import Path
import polars as pl

ROOT=Path(__file__).resolve().parent.parent.parent.parent
def key(s): return re.sub(r'[^a-z0-9]+',' ',(s or '').lower()).strip()

def maps():
    rg={r['mbid']:(r['genres'] or []) for r in pl.read_parquet(ROOT/'data/mb/recording_genres.parquet').iter_rows(named=True)}
    ag=pl.read_parquet(ROOT/'data/mb/artist_genres_alias.parquet')
    by_mbid={r['mbid']:(r['genres'] or []) for r in ag.iter_rows(named=True)}
    by_name={}
    for r in ag.iter_rows(named=True):
        by_name[key(r['artist'])]=r['genres'] or []
    return rg,by_mbid,by_name

EDITOR={
 'jazz':'jazz','blues':'blues','rock':'rock','pop':'pop','hip hop':'hip hop','rap':'hip hop',
 'r&b':'r&b','soul':'soul','funk':'funk','electronic':'electronic','dance':'electronic',
 'edm':'electronic','classical':'classical','country':'country','metal':'metal','latin':'latin',
 'reggae':'reggae','afro':'afrobeat','soundtracks':'soundtrack','folk':'folk','alternative':'alternative',
 'k-pop':'k-pop','christmas':'holiday',
}
def source_genres(meta,source):
    if not meta: return []
    if source=='nts':
        return []
    if source=='deezer':
        return []
    return []

def build():
    rg,by_mbid,by_name=maps(); rows=[]
    c=sqlite3.connect(f'file:{ROOT/"data/corpus.sqlite"}?mode=ro',uri=True); c.row_factory=sqlite3.Row
    for r in c.execute("select pt.playlist_id,pt.position,pt.source_track_id,pt.isrc,pt.mbid,pt.artist,pt.title,p.source,p.meta from playlist_tracks pt join playlists p on p.id=pt.playlist_id"):
        meta=json.loads(r['meta'] or '{}')
        # avoid re-parsing for every row later; source genres small
        gs=[]; how='unknown'
        if r['mbid'] and r['mbid'] in rg: gs=rg[r['mbid']]; how='recording_mbid'
        if not gs:
            gs=by_name.get(key(r['artist']),[]); how='artist_name' if gs else how
        if not gs:
            gs=source_genres(meta,r['source']); how='source' if gs else how
        rows.append({'source':r['source'],'track_key':r['source_track_id'] or r['isrc'] or r['mbid'] or '', 'isrc':r['isrc'],'mbid':r['mbid'],'artist':r['artist'],'title':r['title'],'genres':list(dict.fromkeys(gs))[:8],'genre_source':how})
    k=sqlite3.connect(f'file:{ROOT/"data/kexp.sqlite"}?mode=ro',uri=True); k.row_factory=sqlite3.Row
    pat=re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}')
    seen=set()
    for r in k.execute("select recording_id,artist,artist_ids from plays where is_music=1 and recording_id is not null and recording_id!=''"):
        tid=r['recording_id']
        if tid in seen: continue
        seen.add(tid)
        gs=[]; how='unknown'
        for a in pat.findall(r['artist_ids'] or ''):
            if a in by_mbid: gs+=by_mbid[a]; how='artist_mbid'
        if not gs:
            gs=by_name.get(key(r['artist']),[]); how='artist_name' if gs else how
        rows.append({'source':'kexp','track_key':tid,'isrc':None,'mbid':tid,'artist':r['artist'],'title':None,'genres':list(dict.fromkeys(gs))[:8],'genre_source':how})
    out=pl.DataFrame(rows)
    out.write_parquet(ROOT/'data/mb/track_genres_source.parquet')
    print('rows',out.height)
    print(out.group_by(['source','genre_source']).agg(pl.len().alias('n')).sort(['source','genre_source']))
    print(out.group_by('source').agg(pl.len().alias('tracks'),(pl.col('genres').list.len()>0).sum().alias('with_genre')).sort('source'))

if __name__=='__main__':
    build()
