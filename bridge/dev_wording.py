"""Probe the development wording on the saved pilot, before locking the test."""
from common import *
from worlds import *
import time
model=load_model(135)
data=worlds("dev")
d=read(Path("bridge/dev/unasked.json"))
for desc, intro in [('story',''),('solved','literal')]:
 ctx=[COMMON+w['body']+(d['notes'][i][intro] if intro else '') for i,w in enumerate(data)]
 named={'starting':'starts','final':'ends'}
 for kind in KINDS:
  probes=[(i,p,t) for i,w in enumerate(data) for p,k,t in questions(w['body']) if k==kind]
  for form in [0,1,2]:
   def phrase(p):
    cloze=f"Traveler {p} {named[kind]} in"
    return [ASK.format(kind,p),ASK.format(kind,p).replace('The color is',cloze),cloze][form]
   prompt=[phrase(p) for _,p,_ in probes]
   t=time.time()
   c=model.model(ids(ctx),use_cache=True).cache
   out=model.model(ids(prompt),cache=repeat(c,3),use_cache=True).last_hidden_state[:,-1]
   gen=model.lm_head(out).argmax(1).tolist()
   print(desc,kind,form,sum(i==j for i,j in zip(gen,name_tokens(tok,[r[2] for r in probes]))),round(time.time()-t,2),flush=True)
