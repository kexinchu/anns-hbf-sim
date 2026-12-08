"""Metadata-only authorized CPU audit/LOO freeze; requires terminal GPU artifacts."""
import hashlib,json,os,socket
from pathlib import Path
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');B=Path('/data/bigann1b-gate')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def stat(p):
 s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
def main():
 assert socket.gethostname()=='kexin-server'
 G=R/'resident6/partial_adc64_v1';W=R/'resident6/partial_adc64_watchdog_v1';C=G/'complete.json';T=W/'terminal.json'
 c,t=load(C),load(T);assert c['complete'] and t['complete'] and t['returncode']==0 and t['reason'] is None
 assert t['complete_sha256']==sha(C) and t['freeze_sha256']==c['freeze_sha256']
 pr=load(W/'process.json');assert not Path('/proc/'+str(pr['pid'])).exists()
 sources=['audit_partial_adc_union.py','select_partial_adc_loo.py','run_partial_adc_cpu.py','prepare_partial_adc_cpu_freeze.py']
 membership=R/'resident8/ordinary_entrypoint_performance_membership.json';prior=R/'resident8/ordinary_uniform64_audit_custom6_custom8/per_query.json';routes=R/'resident6/validation2000_routes.npz';rawmeta=R/'resident8/full_pq8x8_complete.json'
 rawsources=load(rawmeta)['sources'];rawpaths=[x['path'] for x in rawsources];assert len(rawpaths)==2
 for src in rawsources:
  p=Path(src['path']);assert p.stat().st_size==src['bytes'] and p.stat().st_mtime_ns==src['mtime_ns']
  with p.open('rb') as f:assert hashlib.sha256(f.read(1048576)).hexdigest()==src['first1MiB_sha256']
 paths=[C,T,G/'manifest.json',G/'rows.jsonl',G/'legacy_parity.json',membership,prior,routes,rawmeta,B/'imi-layout.npz',B/'query.bin',B/'gt.bin',R/'legacy_simulate.py',R/'PARTIAL_ADC_ORDINARY_ADAPTIVE_PROTOCOL.md']+[R/n for n in sources]
 assert sha(R/'legacy_simulate.py')=='bb12dea9e2b842c150ea4350d5e7cff528cdcdc63eb663357ee623f704103fc3'
 assert sha(membership)=='3e23745508090c364f3852081120fea51738619e088c5fde8b5425c985bb1020'
 F=dict(authorized_cpu_audit=True,source_sha256=sha(R/sources[0]),sources={n:sha(R/n) for n in sources},input_sha256={str(p):sha(p) for p in paths},input_stats={str(p):stat(p) for p in [*map(Path,rawpaths),B/'base.bin']},limits=dict(cpu_threads=1,wall_seconds=1800,memory_bytes=16*1024**3,raw_page_bytes=160*1024**3,output_bytes=2*1024**3),gpu_complete_path=str(C),gpu_terminal_path=str(T),membership_path=str(membership),old_audit_path=str(prior),old_audit_key='ordinary_serving_sample64_6_custom_v1',routes_path=str(routes),raw_paths=rawpaths,output=str(R/'resident6/partial_adc64_cpu_audit_v1'),authorization_scope='Root authorized one CPU unionaudit plus predeclaredLOO after source and terminal gates; no GPU or newqueries')
 out=R/'resident6/partial_adc64_cpu_root_freeze_v1.json'
 with out.open('x') as f:json.dump(F,f,indent=2);f.flush();os.fsync(f.fileno())
 print(str(out),sha(out),flush=True)
if __name__=='__main__':main()
