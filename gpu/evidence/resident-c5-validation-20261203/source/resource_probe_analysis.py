"""Observable quantities only. A CTA interval overlap is not a request count."""
import math

def overlap(trace):
 events={}
 for row in trace:
  if len(row)!=12 or row[0]!=row[8] or row[9]<=row[1]:raise ValueError('invalid CTA identity/window')
  for p in (2,5):
   if not row[1]<=row[p]<row[p+1]<=row[9] or row[p+2]<=0:raise ValueError('invalid pass timing')
  events.setdefault(row[0],[]).extend([(row[1],1),(row[9],-1)])
 peak={}
 for sm,ev in events.items():
  count=maximum=0
  for t,delta in sorted(ev):count+=delta;maximum=max(maximum,count)
  assert count==0;peak[sm]=maximum
 return dict(max_observed_cta_overlap=max(peak.values(),default=0),per_sm=peak,physical_outstanding_limit=None)

def summarize(row):
 if len(row['samples'])!=9:raise ValueError('incomplete repetitions')
 values=[]
 for sample in row['samples']:
  if not math.isfinite(sample['event_ns']) or sample['event_ns']<=0:raise ValueError('invalid event timing')
  if len(sample['trace'])!=row['case']['blocks']:raise ValueError('missing CTA')
  values.append(overlap(sample['trace']))
 if row['attributes']['local_size_bytes']!=0:raise ValueError('spilled ILP probe')
 return dict(overlap=values,hardware_accepted=False,physical_outstanding_limit=None)
