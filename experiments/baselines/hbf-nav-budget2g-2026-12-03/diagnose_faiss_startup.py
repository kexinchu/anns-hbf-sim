"""Offline startup diagnostic; no result is a performance measurement."""
import os,time,socket,faulthandler
assert socket.gethostname().split('.')[0]=='cloudsys01'
os.environ['NVIDIA_TF32_OVERRIDE']='0'
faulthandler.enable();faulthandler.dump_traceback_later(30,repeat=True)
t=time.time()
def mark(s):print(s,time.time()-t,flush=True)
mark('before_numpy');import numpy as np
mark('before_faiss');import faiss
mark('before_resources');r=faiss.StandardGpuResources()
mark('before_temp');r.setTempMemory(256*1024**2)
mark('before_config');c=faiss.GpuIndexFlatConfig();c.device=0;c.useFloat16=False
mark('before_index');idx=faiss.GpuIndexFlatL2(r,512,c)
mark('before_add');idx.add(np.zeros((128,512),dtype='f4'))
mark('before_search');d,i=idx.search(np.zeros((1,512),dtype='f4'),10)
mark('complete');print(d,i,flush=True);faulthandler.cancel_dump_traceback_later()
