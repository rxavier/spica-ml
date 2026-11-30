import json, sqlite3, sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer
from spica_transitions.context_text_n import text, MAXLEN, TRACK_MAX

ROOT=Path('/srv/spica/state')
MODEL=Path('models/context/mixed-n-ms-marco-TinyBERT-L-2-v2-no-mb-eplus-lr1e-05/onnx/model_quantized.onnx')

idx=sqlite3.connect(f'file:{ROOT}/index.db?mode=ro', uri=True); idx.row_factory=sqlite3.Row
ana=sqlite3.connect(f'file:{ROOT}/analysis.db?mode=ro', uri=True); ana.row_factory=sqlite3.Row

def meta(tid):
    r=idx.execute('select title,artist,album,year from tracks where id=?',(tid,)).fetchone()
    if r is None: return None
    return (r['artist'] or '', r['title'] or '', r['album'] or '', str(r['year'] or ''), '', '')

def feat(tid):
    r=ana.execute('select bpm,key,key_scale,energy,heads from track_analysis where track_id=?',(tid,)).fetchone()
    if r is None or r['bpm'] is None: return None
    h=json.loads(r['heads'] or '{}')
    f=[0.0]*15
    f[0]=float(r['bpm'])/200.0; f[4]=float(r['energy'] or 0)
    for i,k in enumerate(['mood_aggressive','mood_happy','mood_sad','mood_relaxed','mood_party','mood_acoustic','mood_electronic']):
        f[5+i]=float(h.get(k,0))
    f[12]=float(h.get('danceability',0)); f[13]=float(h.get('timbre',0)); f[14]=float(h.get('voice_instrumental',0))
    return f, r['key'], r['key_scale']

def full_meta(tid):
    m=meta(tid); f=feat(tid)
    if m is None or f is None: return None
    arr,key,scale=f
    return (m[0],m[1],m[2],m[3],key or '',scale or ''), arr

tok=AutoTokenizer.from_pretrained(MODEL.parent)
sess=ort.InferenceSession(str(MODEL), providers=['CPUExecutionProvider'])

def encode(tid):
    mm=full_meta(tid)
    if mm is None: return None
    m,f=mm
    return tok(text({tid:m}, f, tid), add_special_tokens=False, truncation=True,
               max_length=TRACK_MAX)['input_ids']

def encode_group(cand, ctx):
    cids=encode(cand)
    if cids is None: return None
    ctx_seq=[]
    for t in ctx:
        x=encode(t)
        if x is None: return None
        ctx_seq += x + [tok.sep_token_id]
    seq=[tok.cls_token_id]+cids+[tok.sep_token_id]+ctx_seq+[tok.sep_token_id]
    seq=seq[:MAXLEN]
    return seq

picks=[json.loads(l) for l in open(ROOT/'history/alt.picks.jsonl')]
picks=[p for p in picks if p.get('candidate_ids')]
hist=[json.loads(l) for l in open(ROOT/'history/alt.jsonl')]
for h in hist: h['dt']=h['t']
hist.sort(key=lambda x:x['dt'])
rows=[]; skipped={'no_context':0,'no_candidate':0}
for p in picks:
    t=p['t']; cand=list(dict.fromkeys(p['candidate_ids'])); chosen=p['id']
    prior=[h['id'] for h in hist if h['t'] < t]
    ctx=prior[-6:]
    if len(ctx)<6: skipped['no_context']+=1; continue
    seq=encode_group(chosen,ctx)
    if seq is None: skipped['no_candidate']+=1; continue
    # score chosen and all candidates
    chosen_score=None; scores=[]
    for cid in cand:
        s=encode_group(cid,ctx)
        if s is None: continue
        cids=encode(cid)
        arr=np.full((1,MAXLEN), tok.pad_token_id or 0, np.int64)
        mask=np.zeros((1,MAXLEN),np.int64); typ=np.zeros((1,MAXLEN),np.int64)
        arr[0,:len(s)]=s; mask[0,:len(s)]=1
        n0=len(cids)+2
        typ[0,:len(s)]=[0]*min(n0,len(s))+[1]*max(0,len(s)-n0)
        sc=float(sess.run(None, {'input_ids':arr,'attention_mask':mask,'token_type_ids':typ})[0][0,0])
        scores.append((cid,sc))
        if cid==chosen: chosen_score=sc
    if chosen_score is None: skipped['no_candidate']+=1; continue
    rank=1+sum(sc>chosen_score for cid,sc in scores)
    top=max(scores,key=lambda x:x[1])[0]
    rows.append({'t':t,'chosen':chosen,'rank':rank,'k':len(scores),'top1':top==chosen})
print('picks',len(picks),'evaluated',len(rows),'skipped',skipped)
if rows:
    ranks=np.array([r['rank'] for r in rows],float)
    print('MRR',float((1/ranks).mean()),'hit@1',float((ranks<=1).mean()),'hit@5',float((ranks<=5).mean()),'mean rank',float(ranks.mean()))
    print('ks',sorted({r['k'] for r in rows}))
    for r in rows[:10]: print(r)
