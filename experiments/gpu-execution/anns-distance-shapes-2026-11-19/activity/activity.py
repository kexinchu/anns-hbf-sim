"""Import creates no CUDA context. Instantiate/start only in assigned GPU window."""
import ctypes as C
from pathlib import Path
class Activity:
 def __init__(self,path,library=None):
  self.path=Path(path).resolve();self.lib=C.CDLL(str(library or Path(__file__).with_name('libactivity.so')))
  self.lib.activity_start.argtypes=[C.c_char_p];self.lib.activity_start.restype=C.c_int
  self.lib.activity_stop.argtypes=[];self.lib.activity_stop.restype=C.c_int
  self.lib.activity_mark.argtypes=[C.c_char_p];self.lib.activity_mark.restype=C.c_int
  self.running=False
 def start(self):
  status=self.lib.activity_start(str(self.path).encode())
  if status:raise RuntimeError(f'CUPTI activity start failed {status}; preserve {self.path}; stop, no permission bypass')
  self.running=True;return self
 def mark(self,label):
  status=self.lib.activity_mark(label.encode())
  if status:raise RuntimeError(f'CUPTI activity marker failed {status}')
 def stop(self):
  if not self.running:return
  self.running=False;status=self.lib.activity_stop()
  if status:raise RuntimeError(f'CUPTI incomplete/errors/drops {status}; inspect {self.path}; do not use as complete kernel sum')
