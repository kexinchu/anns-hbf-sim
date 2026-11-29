import pathlib,gzip,subprocess,json,time
p=pathlib.Path('calibration/check-scan-v1');protocol=json.loads((p/'protocol.json').read_text());cases=[]
for c in protocol['cases']:
 stem=f"{c['mode']}-{c['bytes']}";outputs=[];timings=[]
 raw=gzip.decompress(pathlib.Path('calibration/random-window-v2/input.gz').read_bytes()) if c['bytes']==256 else gzip.decompress((p/'prefix2048.input.gz').read_bytes())
 for label,exe in [('before','/tmp/random-window-check-o2/turnover_probe'),('after','/tmp/check-scan-linear/turnover_probe')]:
  start=time.monotonic();r=subprocess.run([exe,str(c['bytes']),'128','3072',c['mode']],input=raw,capture_output=True,timeout=600);wall=time.monotonic()-start
  (p/f'{stem}-{label}.jsonl.gz').write_bytes(gzip.compress(r.stdout,mtime=0));(p/f'{stem}-{label}.stderr').write_bytes(r.stderr);(p/f'{stem}-{label}.status.json').write_text(json.dumps({'exit':r.returncode,'wall_seconds':wall})+'\n');assert r.returncode==0
  outputs.append((r.stdout,r.stderr));timings.append(wall)
 assert outputs[0]==outputs[1],stem
 cases.append({'case':c,'exact_stdout_stderr':True,'cpu_wall_seconds_before_after':timings});print(stem,timings,flush=True)
(p/'comparison.json').write_text(json.dumps({'cases':cases,'hardware_calibrated':False,'full_4096_long_run_completed':False,'performance_ready':False},indent=2)+'\n')
