"""Small remote CPU parser/residency/reset toy; never run in GPU timing window."""
import pathlib,tempfile,struct,json,subprocess,argparse,socket
assert socket.gethostname().split('.')[0]=='cloudsys01'
p=argparse.ArgumentParser();p.add_argument('--binary',required=True);a=p.parse_args()
with tempfile.TemporaryDirectory(prefix='hbf-sense-toy-') as td:
 d=pathlib.Path(td);(d/'hot.u32').write_bytes(struct.pack('<I',0));(d/'empty.u32').write_bytes(b'')
 events=[(0,0,1,1,0,0),(0,0,1,2,0,0),(0,0,1,2,1,0),(0,0,2,2,0,0)]
 (d/'events.bin').write_bytes(b''.join(struct.pack('<6I',*e) for e in events));(d/'raw.u64').write_bytes(struct.pack('<Q',0))
 for reset,expected in [(0,[8,5,3]),(1,[8,6,6])]:
  lines=[f'1 modulo {reset} 0 1 4',f'8192 4096 128 1 {d}/hot.u32',f'8192 4096 128 0 {d}/empty.u32',f'8192 2048 2048 0 {d}/empty.u32','2']+[f'{d}/events.bin 4 {d}/raw.u64 1 0 1']*2
  cfg=d/f'{reset}.cfg';out=d/f'{reset}.json';cfg.write_text('\n'.join(lines)+'\n');subprocess.run([a.binary,str(cfg),str(out)],check=True);r=json.loads(out.read_text());assert not r['latency_valid']
  if 'compulsory_global_distinct_external_pages' in r:
   assert r['compulsory_global_distinct_external_pages']=={'graph':0,'code':2,'raw':1} and r['compulsory_global_max_bank_senses']==3
  actual=[]
  for v in r['variants']:
   assert v['types']['graph']['resident_references']==2 and v['types']['graph']['bank_buffer_misses_senses']==0
   actual.append(sum(x['bank_buffer_misses_senses'] for x in v['types'].values()))
  assert actual==expected,(reset,actual,expected)
 (d/'cross.bin').write_bytes(struct.pack('<6I',0,0,1,2,15887,0))
 for raw_count in [1,2]:
  (d/'raw-cross.u64').write_bytes(struct.pack('<Q',0)*raw_count)
  lines=['1 modulo 0 0 1 15888',f'2033664 128 128 0 {d}/empty.u32',f'2097216 132 132 1 {d}/hot.u32',f'32538624 2048 2048 0 {d}/empty.u32','1',f'{d}/cross.bin 1 {d}/raw-cross.u64 {raw_count} 0 1']
  cfg=d/f'cross{raw_count}.cfg';out=d/f'cross{raw_count}.json';cfg.write_text('\n'.join(lines)+'\n');subprocess.run([a.binary,str(cfg),str(out)],check=True);r=json.loads(out.read_text())
  for v in r['variants']:
   c=v['types']['code'];raw=v['types']['raw'];assert c['logical_page_references']==2 and c['resident_references']==1 and c['bank_buffer_misses_senses']==1
   assert raw['logical_page_references']==raw_count and raw['bank_buffer_misses_senses']==1 and raw['bank_buffer_hits']==raw_count-1
print(json.dumps({'passed':True,'checks':['binary_event_parser','resident_filter','namespaces_share_bank','raw_after_navigation','retain_vs_batch_reset','LRU_slots1_2_4','real_PQ132_cross_4KiB_and_2MiB','vector_vs_page_reference_counts'],'latency_valid':False}))
