"""Prepare keyed CAMP cache once, before launching experiments."""
import argparse,re
from pathlib import Path
import torch
from transformers import T5Tokenizer,T5EncoderModel
from camp_data import read_split,ALIASES
p=argparse.ArgumentParser()
p.add_argument('--data-dir',type=Path,required=True)
p.add_argument('--model',required=True,help='Local ProtT5 model directory or Hugging Face identifier')
p.add_argument('--output',type=Path,default=Path('camp_prott5.pt'))
p.add_argument('--device',default='cuda:0')
a=p.parse_args()
if a.output.exists(): raise FileExistsError(a.output)
tok=T5Tokenizer.from_pretrained(a.model,do_lower_case=False)
model=T5EncoderModel.from_pretrained(a.model).to(a.device).eval()
if a.device.startswith('cuda'): model.half()
cache={}
for split in ALIASES:
    for g in read_split(a.data_dir,split):
        seq=getattr(g,'sequence','')
        if not seq: raise ValueError(f'{g.source_path}: sequence missing; use CSV with sequence column or graph.sequence')
        seq=re.sub('[UZOB]','X',seq.upper())
        inputs=tok(' '.join(seq),return_tensors='pt',add_special_tokens=True).to(a.device)
        with torch.inference_mode(): out=model(**inputs).last_hidden_state[0,:len(seq)].float().mean(0).cpu()
        cache[g.source_path]=out
        if len(cache)%100==0: print(f'Encoded {len(cache)}',flush=True)
a.output.parent.mkdir(parents=True,exist_ok=True)
torch.save(cache,a.output)
print(f'Saved {len(cache)} keyed embeddings: {a.output}')
