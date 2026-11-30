"""Metadata-only context cross-encoder: artist/title/album/year/genres.

Pilot: target-artist holdout. No bpm/key/audio. Genre comes from MB artist tags.
"""
from __future__ import annotations
import argparse, json, re, zlib
from pathlib import Path
import numpy as np, polars as pl, torch

ROOT=Path(__file__).resolve().parent.parent
CTX=ROOT/'data/final/context'; TRACKS=ROOT/'data/final/tracks.parquet'
GENRES=ROOT/'data/mb/track_genres.parquet'; OUT=ROOT/'data/final/text_meta'
MAXLEN=256; TRACK_MAX=64; MODEL='cross-encoder/ms-marco-TinyBERT-L-2-v2'
MODEL_DIR=ROOT/'models/context'

def key(s): return re.sub(r'[^a-z0-9]+',' ',(s or '').lower()).strip()

def load():
    tk=pl.read_parquet(TRACKS); meta={r['id']:r for r in tk.iter_rows(named=True)}
    ag=pl.read_parquet(GENRES); gen={r['id']: (r['genres'] or []) for r in ag.iter_rows(named=True)}
    return meta,gen

def ttext(m,g): return f"{m['artist']} — {m['title']}" + (f" [{m['album']}]" if m['album'] else "") + (f" ({m['year']})" if m['year'] else "") + f" | genre: {', '.join(g[:5]) if g else 'unknown'}"

def gsplit(a):
    h=zlib.crc32(key(a).encode())%10
    return 'train' if h<8 else ('val' if h==8 else 'test')

def build():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL); meta,gen=load()
    frames=[pl.read_parquet(CTX/f'{s}.parquet') for s in ('train','val','test')]
    rows=[]
    for f in frames:
        for r in f.iter_rows(named=True):
            r['meta_split']=gsplit(meta[r['pos_id']]['artist']); rows.append(r)
    print('groups',len(rows),pl.DataFrame({'split':[r['meta_split'] for r in rows]}).group_by('split').len().sort('split').to_dicts())
    for split in ('train','val','test'):
        sel=[r for r in rows if r['meta_split']==split]
        per=16; total=len(sel)*per
        ids=np.full((total,MAXLEN),tok.pad_token_id or 0,np.int16); mask=np.zeros((total,MAXLEN),np.int16)
        typ=np.zeros((total,MAXLEN),np.int16); labels=np.zeros(total,np.int8)
        for gi,r in enumerate(sel):
            cids=tok(ttext(meta[r['pos_id']],gen.get(r['pos_id'],[])),add_special_tokens=False,truncation=True,max_length=TRACK_MAX)['input_ids']
            ctx=[]
            for tid in r['ctx_ids'][-6:]:
                ctx+=tok(ttext(meta[tid],gen.get(tid,[])),add_special_tokens=False,truncation=True,max_length=TRACK_MAX)['input_ids']+[tok.sep_token_id]
            for j,cand in enumerate([r['pos_id']]+r['neg_ids']):
                if j:
                    cids=tok(ttext(meta[cand],gen.get(cand,[])),add_special_tokens=False,truncation=True,max_length=TRACK_MAX)['input_ids']
                seq=[tok.cls_token_id]+cids+[tok.sep_token_id]+ctx+[tok.sep_token_id]
                seq=seq[:MAXLEN]; at=gi*per+j
                ids[at,:len(seq)]=seq; mask[at,:len(seq)]=1
                n0=len(cids)+2; typ[at,:len(seq)]=[0]*min(n0,len(seq))+[1]*max(0,len(seq)-n0)
                labels[at]=1 if j==0 else 0
        out=OUT/split; out.mkdir(parents=True,exist_ok=True)
        np.save(out/'input_ids.npy',ids); np.save(out/'attention_mask.npy',mask)
        np.save(out/'token_type_ids.npy',typ); np.save(out/'labels.npy',labels)
        (out/'meta.json').write_text(json.dumps({'groups':len(sel),'k':15}))
        print(split,len(sel),'groups',total,'pairs',flush=True)

def load_split(s):
    d=OUT/s; return (np.load(d/'input_ids.npy',mmap_mode='r'),np.load(d/'attention_mask.npy',mmap_mode='r'),np.load(d/'token_type_ids.npy',mmap_mode='r'),np.load(d/'labels.npy'))

def metrics(r):
    r=np.asarray(r,float); nd=np.where(r<=5,1/np.log2(r+1),0)
    return {'n':len(r),'mrr':float((1/r).mean()),'hit@1':float((r<=1).mean()),'hit@5':float((r<=5).mean())}

class Pairs:
    def __init__(self,a): self.a=a
    def __len__(self): return len(self.a[3])
    def __getitem__(self,i):
        ids,mask,typ,lab=self.a
        return (torch.from_numpy(ids[i].astype(np.int64)),torch.from_numpy(mask[i].astype(np.int64)),torch.from_numpy(typ[i].astype(np.int64)),torch.tensor(float(lab[i])))

def evaluate(model,a,device,batch=256):
    from torch.utils.data import DataLoader
    model.eval(); out=[]
    with torch.no_grad():
        for ids,mask,typ,_ in DataLoader(Pairs(a),batch_size=batch):
            ids=ids.to(device); mask=mask.to(device); typ=typ.to(device)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
                s=model(input_ids=ids,attention_mask=mask,token_type_ids=typ).logits.squeeze(-1)
            out.append(s.float().cpu().numpy())
    s=np.concatenate(out).reshape(-1,16); r=(s>s[:,:1]).sum(1)+1
    return metrics(r)

def train(epochs=8,lr=1e-5,batch=128):
    from torch.utils.data import DataLoader,Subset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(42); np.random.seed(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr=load_split('train'); va=load_split('val'); te=load_split('test')
    model=AutoModelForSequenceClassification.from_pretrained(MODEL,num_labels=1).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.01); lossf=torch.nn.BCEWithLogitsLoss()
    best=-1; out=MODEL_DIR/'meta-artist-holdout'
    for ep in range(1,epochs+1):
        model.train(); idx=[]
        for g in range(len(tr[3])//16):
            idx.append(g*16)
            for j in np.random.choice(np.arange(1,16),8,replace=False): idx.append(g*16+j)
        idx=np.array(idx); np.random.shuffle(idx)
        ds=Subset(Pairs(tr),idx.tolist()); loader=DataLoader(ds,batch_size=batch,shuffle=False,num_workers=4,pin_memory=True)
        total=0
        for ids,mask,typ,lab in loader:
            ids=ids.to(device); mask=mask.to(device); typ=typ.to(device); lab=lab.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
                s=model(input_ids=ids,attention_mask=mask,token_type_ids=typ).logits.squeeze(-1); loss=lossf(s,lab)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); total+=float(loss)*len(lab)
        v=evaluate(model,va,device); print(f'epoch {ep}: loss {total/len(ds):.4f} val {v}',flush=True)
        if v['mrr']>best: best=v['mrr']; model.save_pretrained(out); AutoTokenizer.from_pretrained(MODEL).save_pretrained(out)
    model=AutoModelForSequenceClassification.from_pretrained(out).to(device)
    res={'best_val':best,'test':evaluate(model,te,device)}
    (out/'metrics.json').write_text(json.dumps(res,indent=2)); print('TEST',res)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('cmd',choices=('build','train')); p.add_argument('--epochs',type=int,default=8); a=p.parse_args()
    build() if a.cmd=='build' else train(epochs=a.epochs)
