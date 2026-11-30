"""Ingest WFMU playlist pages.

WFMU is freeform radio; playlists are human DJ sequences with artist/title/
album/label/year. No MBID/ISRC; source-keyed identity only.
"""
from __future__ import annotations
import re, time
from html.parser import HTMLParser
import httpx
import xml.etree.ElementTree as ET
from . import corpus

FEED='https://wfmu.org/playlistfeed.xml'
UA={'User-Agent':'spica-transitions/0.1 (local research)'}

class Tables(HTMLParser):
    def __init__(self):
        super().__init__(); self.tables=[]; self.table=None; self.row=None; self.cell=None
    def handle_starttag(self, tag, attrs):
        if tag=='table':
            if self.table is None: self.table=[]
        elif tag=='tr' and self.table is not None: self.row=[]
        elif tag in ('td','th') and self.row is not None: self.cell=[]
    def handle_endtag(self, tag):
        if tag=='table' and self.table is not None:
            self.tables.append(self.table); self.table=None
        elif tag=='tr' and self.row is not None:
            self.table.append(self.row); self.row=None
        elif tag in ('td','th') and self.cell is not None:
            self.row.append(' '.join(''.join(self.cell).split())); self.cell=None
    def handle_data(self, data):
        if self.cell is not None: self.cell.append(data)

def _tracks(html):
    p=Tables(); p.feed(html)
    for t in p.tables:
        if not t: continue
        head=[c.lower() for c in t[0]]
        if 'artist' in head and 'track' in head:
            ai=head.index('artist'); ti=head.index('track')
            out=[]
            for row in t[1:]:
                if len(row)<=max(ai,ti): continue
                artist=row[ai].strip(); title=row[ti].strip()
                if not artist or not title or title.lower() in ('','track'): continue
                if '→' in title: title=title.split('→',1)[0].strip()
                title=re.sub(r'^["\']|["\']$','',title).strip()
                album=row[head.index('album')] if 'album' in head and len(row)>head.index('album') else None
                year=row[head.index('year')] if 'year' in head and len(row)>head.index('year') else None
                out.append({'source_track_id':None,'isrc':None,'mbid':None,'artist':artist,'title':title,'album':album or None,'duration':None})
            return out
    return []

def _feed(limit):
    r=httpx.get(FEED,headers=UA,timeout=30,follow_redirects=True); r.raise_for_status()
    root=ET.fromstring(r.content)
    out=[]
    for item in root.iter('item'):
        link=item.findtext('link') or ''
        title=item.findtext('title') or ''
        if '/playlists/shows/' in link:
            out.append((link,title))
        if len(out)>=limit: break
    return out

def run(max_playlists=50, interval=0.2):
    conn=corpus.connect(); saved=seen=0
    for url,title in _feed(max_playlists*3):
        if saved>=max_playlists: break
        seen+=1
        sid=url.rstrip('/').split('/')[-1]
        if corpus.has_playlist(conn,'wfmu',sid): continue
        try:
            r=httpx.get(url,headers=UA,timeout=30,follow_redirects=True); r.raise_for_status()
        except Exception as e:
            print('failed',url,e,flush=True); continue
        tracks=_tracks(r.text)
        if not 5<=len(tracks)<=150: continue
        if len({t['artist'].lower() for t in tracks})<3: continue
        corpus.save_playlist(conn,'wfmu',sid,title,None,url,tracks,{'url':url})
        saved+=1; print(f'  saved {saved}: {title!r} ({len(tracks)} tracks)',flush=True)
        time.sleep(interval)
    print(f'done: seen {seen}, saved {saved}',flush=True)
