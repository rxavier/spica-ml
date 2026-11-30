"""Build a full MusicBrainz recording artist/title index from the core dump."""
from __future__ import annotations
import subprocess
from pathlib import Path
import duckdb

ROOT=Path(__file__).resolve().parent.parent.parent.parent
ARCHIVE=Path('/media/tmp/spica-transition-dumps/mb/mbdump.tar.bz2')
DUMP=Path('/media/tmp/spica-transition-dumps/mb/mbdump')
SIMPLE=ROOT/'data/mb/simple'
OUT=ROOT/'data/mb/recordings.parquet'

def extract():
    DUMP.mkdir(parents=True,exist_ok=True)
    for f in ('recording','artist_credit'):
        if not (DUMP/f).exists():
            print('extracting',f,flush=True)
            subprocess.run(['tar','-xjf',str(ARCHIVE),'-C',str(DUMP.parent),f'mbdump/{f}'],check=True)

def cut():
    SIMPLE.mkdir(parents=True,exist_ok=True)
    fields={'recording':[1,2,3,4],'artist_credit':[1,2]}
    for t,fs in fields.items():
        src=DUMP/t; dst=SIMPLE/f'{t}.tsv'
        if dst.exists() and dst.stat().st_size>0: continue
        print('cut',t,flush=True)
        with dst.open('wb') as fh:
            subprocess.run(['cut','-f'+','.join(str(x) for x in fs),str(src)],stdout=fh,check=True)

def build():
    extract(); cut()
    con=duckdb.connect(); con.execute("SET memory_limit='8GB'")
    con.execute(f"SET temp_directory='{ROOT/'data/mb/tmp'}'")
    con.execute(f"""CREATE VIEW rec AS SELECT * FROM read_csv('{SIMPLE/'recording.tsv'}', delim='\\t', header=false, quote='', escape='', nullstr='\\N', columns={{'id':'BIGINT','gid':'VARCHAR','name':'VARCHAR','artist_credit':'BIGINT'}})""")
    con.execute(f"""CREATE VIEW ac AS SELECT * FROM read_csv('{SIMPLE/'artist_credit.tsv'}', delim='\\t', header=false, quote='', escape='', nullstr='\\N', columns={{'id':'BIGINT','name':'VARCHAR'}})""")
    con.execute("""
    COPY (
      SELECT rec.gid mbid, rec.name title, ac.name artist,
             lower(regexp_replace(ac.name, '[^a-z0-9]+', ' ', 'g')) akey,
             lower(regexp_replace(rec.name, '[^a-z0-9]+', ' ', 'g')) tkey
      FROM rec JOIN ac ON ac.id=rec.artist_credit
      WHERE rec.gid IS NOT NULL AND rec.name IS NOT NULL
    ) TO 'data/mb/recordings.parquet' (FORMAT PARQUET)
    """)
    print('rows',con.execute("SELECT count(*) FROM read_parquet('data/mb/recordings.parquet')").fetchone()[0],flush=True)

if __name__=='__main__': build()
