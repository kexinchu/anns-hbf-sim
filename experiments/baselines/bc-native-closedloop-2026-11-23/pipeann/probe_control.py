import pathlib,subprocess,time,json,os,sys
root=pathlib.Path('/home/kec23008/bc-native-closedloop-20261123');out=pathlib.Path(sys.argv[1]);args=sys.argv[2:]
p=subprocess.Popen(['python3',str(root/'runtimes/pipeann/run_case.py'),'--output',str(out),*args])
seen={};max_threads={}
def read(p):
 try:return pathlib.Path(p).read_text()
 except (OSError,UnicodeError):return ''
def tree(pid):
 yield pid
 for child in read(f'/proc/{pid}/task/{pid}/children').split():yield from tree(int(child))
while p.poll() is None:
 for pid in tree(p.pid):
  try:exe=os.readlink(f'/proc/{pid}/exe')
  except OSError:continue
  if 'search_disk_index_' not in exe:continue
  d=seen.setdefault(str(pid),{'exe':exe,'fds':{},'threads':{}})
  for fd in pathlib.Path(f'/proc/{pid}/fdinfo').glob('*'):
   try:target=os.readlink(f'/proc/{pid}/fd/{fd.name}')
   except OSError:continue
   if 'index_disk.index' in target or 'io_uring' in target or target.endswith('_disk.index'):
    info=read(fd);entry={'target':target,'fdinfo':info}
    if target.endswith('_disk.index'):
     flags=next((int(x.split()[1],8) for x in info.splitlines() if x.startswith('flags:')),0)
     entry['o_direct']=bool(flags&os.O_DIRECT)
    d['fds'][fd.name]=entry
  for t in pathlib.Path(f'/proc/{pid}/task').glob('*'):
   status=read(t/'status');lines=[x for x in status.splitlines() if x.startswith(('Name:','Cpus_allowed_list:'))]
   if lines:d['threads'][t.name]=lines
 time.sleep(.02)
rc=p.wait();out.mkdir(parents=True,exist_ok=True)
(out/'live_fd_affinity.json').write_text(json.dumps({'exit_code':rc,'processes':seen,'scope':'Probe-only live file flags, ring fdinfo, and thread affinity; observer time not performance evidence.'},indent=2)+'\n')
raise SystemExit(rc)
