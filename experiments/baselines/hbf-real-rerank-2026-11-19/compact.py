import json
a=json.load(open('result.json'))['summary'];j=json.load(open('joined.json'))
for B in (1,32,128):
 f=next(v for v in a if v['batch']==B and v['format']=='fp32')
 b=next(v for v in a if v['batch']==B and v['format']=='bf16')
 print(B,100*(1-b['e2e_host_payload_us']/f['e2e_host_payload_us']))
for v in j:
 if v['batch']==128 and v['scenario']=='repacked_format_pages':
  print({k:v[k] for k in ['format','tr_us','hbf_us','serial_conditional_us','senses']})
