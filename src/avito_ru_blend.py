"""Apply fixed A+Ru blend to provided A and QA prediction CSVs; no labels read."""
import argparse,csv,json,math
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--a',type=Path,required=True); p.add_argument('--qa',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--a-metrics',type=Path,default=Path('runs/ensemble_nested_tiny_gate/metrics.json')); p.add_argument('--threshold-mode',choices=['A','0.5'],default='A'); args=p.parse_args()
def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
 if len({r['row_id'] for r in rows})!=len(rows): raise ValueError(f'duplicate row_id in {path}')
 return rows
arows=read(args.a); qrows=read(args.qa); qmap={r['row_id']:r for r in qrows}
if set(qmap)!={r['row_id'] for r in arows}: raise ValueError('A and QA row IDs differ')
metrics=json.loads(args.a_metrics.read_text(encoding='utf8')); thresholds=metrics['final_thresholds']['blend_vertical'] if args.threshold_mode=='A' else None
result=[]
for src in arows:
 q=qmap[src['row_id']]
 if any(src[k]!=q[k] for k in ('chat_id','vertical')): raise ValueError('A and QA identity mismatch')
 ac={}
 for x in json.loads(src['candidates_json']):
  v=float(x['confidence'])
  if not math.isfinite(v) or not 0<=v<=1: raise ValueError('invalid A confidence')
  ac[x['text']]=max(ac.get(x['text'],0),v)
 qc={}
 for x in json.loads(q['nbest']):
  v=float(x['score'])
  if not math.isfinite(v): raise ValueError('invalid QA margin')
  qc[x['text']]=max(qc.get(x['text'],-math.inf),v)
 maxval=max([0.]+list(qc.values())); den=math.exp(-maxval)+sum(math.exp(v-maxval) for v in qc.values()); qp={k:math.exp(v-maxval)/den for k,v in qc.items()}; mix={k:(ac.get(k,0)+qp.get(k,0))/2 for k in ac.keys()|qp.keys()}
 best,confidence=min(mix.items(),key=lambda x:(-x[1],x[0])) if mix else ('NONE',0.0); threshold=thresholds[src['vertical']] if thresholds else .5; pred=best if confidence>=threshold else 'NONE'; result.append((src['row_id'],src['chat_id'],src['vertical'],pred,confidence,best,threshold))
args.output.parent.mkdir(parents=True,exist_ok=True)
with args.output.open('x',encoding='utf8',newline='') as f:
 w=csv.writer(f); w.writerow(['row_id','chat_id','vertical','target_price','confidence','top_text','threshold']); w.writerows(result)
print(json.dumps({'rows':len(result),'output':str(args.output),'threshold_mode':args.threshold_mode,'warning':'QA softmax uses saved nbest plus NONE; scores are not equally calibrated'}))
