"""Temporary IP-whitelisted token URL for one immutable server-to-server file."""
import argparse,http.server,socketserver,secrets,json,time,os,hashlib,signal
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--file',type=Path,required=True);p.add_argument('--bind',required=True);p.add_argument('--client',required=True);p.add_argument('--metadata',type=Path,required=True);a=p.parse_args()
assert not a.metadata.exists();source=a.file.resolve();assert source.is_file();token=secrets.token_urlsafe(32);stat=source.stat();expires=time.monotonic()+1800
signal.alarm(1800)
def digest():
 h=hashlib.sha256()
 with source.open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
expected=digest()
class Handler(http.server.BaseHTTPRequestHandler):
 def do_GET(self):
  self.connection.settimeout(30)
  if self.client_address[0]!=a.client or self.path!='/'+token:self.send_error(403);return
  s=source.stat()
  if s.st_size!=stat.st_size or s.st_mtime_ns!=stat.st_mtime_ns:self.send_error(409);return
  self.send_response(200);self.send_header('Content-Length',str(stat.st_size));self.send_header('Content-Type','application/octet-stream');self.end_headers()
  try:
   with source.open('rb') as f:
    while b:=f.read(1024**2):
     if time.monotonic()>=expires:break
     self.wfile.write(b)
  except (BrokenPipeError,TimeoutError,ConnectionResetError):pass
 def log_message(self,*args):pass
with http.server.HTTPServer((a.bind,0),Handler) as server:
 server.timeout=1
 a.metadata.write_text(json.dumps(dict(pid=os.getpid(),bind=a.bind,port=server.server_address[1],client=a.client,path='/'+token,file=str(source),bytes=stat.st_size,sha256=expected,lifetime_seconds=1800)))
 while time.monotonic()<expires:server.handle_request()
