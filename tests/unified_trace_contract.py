"""Independent trace validator: causal intervals and separate wall/model domains."""
import json,sys,copy

def validate(rows):
 previous=0;serial_extra=0;gpu_sum=0
 for r in rows:
  assert r['previous_ps']==previous
  fetched=r['fetched_ps'];start=r['consume_start_ps'];memory=r['hbm_read_end_ps'];gpu=r['cuda_end_ps'];end=r['finish_ps'];duration=r['cuda_envelope_ps']
  assert fetched>=previous and start==fetched+1 and memory>start and duration>=0
  assert gpu==start+duration and end==max(memory,gpu)
  assert r['serial_sensitivity_end_ps']==memory+duration
  serial_extra+=memory+duration-end;gpu_sum+=duration;previous=end
 return {'batches':len(rows),'unified_service_ps':previous,'cuda_envelope_ps':gpu_sum,'serial_extra_ps':serial_extra}

sample=[{'previous_ps':0,'fetched_ps':10,'consume_start_ps':11,'hbm_read_end_ps':31,'cuda_end_ps':21,'cuda_envelope_ps':10,'finish_ps':31,'serial_sensitivity_end_ps':41}, {'previous_ps':31,'fetched_ps':40,'consume_start_ps':41,'hbm_read_end_ps':51,'cuda_end_ps':71,'cuda_envelope_ps':30,'finish_ps':71,'serial_sensitivity_end_ps':81}]
assert validate(sample)['serial_extra_ps']==20
for field in ('previous_ps','consume_start_ps','cuda_end_ps','finish_ps','serial_sensitivity_end_ps'):
 bad=copy.deepcopy(sample);bad[1][field]+=1
 try:validate(bad)
 except AssertionError:pass
 else:raise AssertionError('validator missed mutation '+field)
if len(sys.argv)>1:print(json.dumps(validate([json.loads(x) for x in open(sys.argv[1])]),indent=2))
else:print('PASS max-plus oracle and five timing mutations')
