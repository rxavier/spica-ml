"""Build canonical full-dump MusicBrainz genre tables."""
from __future__ import annotations
import subprocess
from pathlib import Path
import duckdb

ROOT=Path(__file__).resolve().parent.parent.parent.parent
ARCHIVE=Path('/media/tmp/spica-transition-dumps/mb/mbdump.tar.bz2')
DERIVED=Path('/media/tmp/spica-transition-dumps/mb/mbdump-derived.tar.bz2')
DUMP=Path('/media/tmp/spica-transition-dumps/mb/mbdump')
SIMPLE=ROOT/'data/mb/simple'
MB=ROOT/'data/mb'

FIELDS={
 'genre':[1,2,3],
 'tag':[1,2,3],
 'recording_tag':[1,2,3],
 'artist_tag':[1,2,3],
 'artist':[1,2,3],
 'artist_alias':[1,2,3],
 'recording':[1,2,3,4],
}
SCHEMAS={
 'genre':{'id':'BIGINT','gid':'VARCHAR','name':'VARCHAR'},
 'tag':{'id':'BIGINT','name':'VARCHAR','ref_count':'BIGINT'},
 'recording_tag':{'recording':'BIGINT','tag':'BIGINT','count':'BIGINT'},
 'artist_tag':{'artist':'BIGINT','tag':'BIGINT','count':'BIGINT'},
 'artist':{'id':'BIGINT','gid':'VARCHAR','name':'VARCHAR'},
 'artist_alias':{'id':'BIGINT','artist':'BIGINT','name':'VARCHAR'},
 'recording':{'id':'BIGINT','gid':'VARCHAR','name':'VARCHAR','artist_credit':'BIGINT'},
}

def extract():
    DUMP.mkdir(parents=True,exist_ok=True)
    core=[t for t in ('genre','artist','artist_alias') if not (DUMP/t).exists()]
    derived=[t for t in ('tag','recording_tag','artist_tag') if not (DUMP/t).exists()]
    if not (DUMP/'recording').exists(): core.append('recording')
    if core:
        subprocess.run(['tar','-xjf',str(ARCHIVE),'-C',str(DUMP.parent)]+[f'mbdump/{t}' for t in core],check=True)
    if derived:
        subprocess.run(['tar','-xjf',str(DERIVED),'-C',str(DUMP.parent)]+[f'mbdump/{t}' for t in derived],check=True)

def cut():
    SIMPLE.mkdir(parents=True,exist_ok=True)
    for t,fs in FIELDS.items():
        src=DUMP/t; dst=SIMPLE/f'{t}.tsv'
        if dst.exists() and dst.stat().st_size>0: continue
        print('cut',t,flush=True)
        with dst.open('wb') as fh:
            subprocess.run(['cut','-f'+','.join(str(x) for x in fs),str(src)],stdout=fh,check=True)

def build():
    extract(); cut()
    con=duckdb.connect(); con.execute("SET memory_limit='8GB'")
    con.execute(f"SET temp_directory='{ROOT/'data/mb/tmp'}'")
    for t,s in SCHEMAS.items():
        cols=', '.join(f"'{k}': '{v}'" for k,v in s.items())
        con.execute(f"CREATE TABLE {t} AS SELECT * FROM read_csv('{SIMPLE/(t+'.tsv')}',delim='\\t',header=false,quote='',escape='',nullstr='\\N',columns={{{cols}}})")
    con.execute("""
    CREATE TABLE tag_genre AS
    SELECT t.id, lower(t.name) tag, g.name genre
    FROM tag t JOIN genre g ON lower(t.name)=lower(g.name)
    """)
    con.execute("""
    COPY (
      WITH ranked AS (
        SELECT r.gid mbid, tg.genre, rt.count,
               row_number() OVER (PARTITION BY r.gid ORDER BY rt.count DESC, tg.genre) rn
        FROM recording_tag rt
        JOIN tag_genre tg ON tg.id=rt.tag
        JOIN recording r ON r.id=rt.recording
      )
      SELECT mbid, list(genre) genres, sum(count) votes
      FROM ranked WHERE rn<=6 GROUP BY mbid
    ) TO 'data/mb/recording_genres_full.parquet' (FORMAT PARQUET)
    """)
    con.execute("""
    COPY (
      WITH ranked AS (
        SELECT a.gid mbid, a.name artist, tg.genre, atag.count,
               row_number() OVER (PARTITION BY a.gid ORDER BY atag.count DESC, tg.genre) rn
        FROM artist_tag atag
        JOIN tag_genre tg ON tg.id=atag.tag
        JOIN artist a ON a.id=atag.artist
      )
      SELECT mbid, artist, list(genre) genres, sum(count) votes
      FROM ranked WHERE rn<=6 GROUP BY mbid,artist
    ) TO 'data/mb/artist_genres_full.parquet' (FORMAT PARQUET)
    """)
    con.execute("""
    COPY (
      WITH ranked AS (
        SELECT aa.name artist, a.gid mbid, tg.genre, atag.count,
               row_number() OVER (PARTITION BY aa.name,a.gid ORDER BY atag.count DESC, tg.genre) rn
        FROM artist_tag atag
        JOIN tag_genre tg ON tg.id=atag.tag
        JOIN artist a ON a.id=atag.artist
        JOIN artist_alias aa ON aa.artist=a.id
      )
      SELECT artist, mbid, list(genre) genres, sum(count) votes
      FROM ranked WHERE rn<=6 GROUP BY artist,mbid
    ) TO 'data/mb/artist_genres_alias_full.parquet' (FORMAT PARQUET)
    """)
    for f in ('recording_genres_full','artist_genres_full','artist_genres_alias_full'):
        print(f,con.execute(f"SELECT count(*) FROM read_parquet('{MB/(f+'.parquet')}')").fetchone()[0],flush=True)

if __name__=='__main__': build()
