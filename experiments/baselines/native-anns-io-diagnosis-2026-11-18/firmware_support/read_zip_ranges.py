"""Read only ZIP metadata and selected document members via bounded HTTP ranges.
Never execute software, fetch executable payload, or download the complete ZIP.
"""
import argparse,hashlib,json,struct,urllib.request,zlib
from pathlib import Path
URL='https://website-cdn.ymtc.com/resources/file/20261105/91b56e551cf95389d2570df8a796c6da.zip'
ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--member',action='append',default=[]);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
log=[]
def fetch(begin,end,label):
    req=urllib.request.Request(URL,headers={'Range':f'bytes={begin}-{end}','Accept-Encoding':'identity'})
    with urllib.request.urlopen(req,timeout=30) as r:
        headers=dict(r.headers);assert r.status==206,('STOP: Range unsupported',r.status)
        assert r.headers.get('Content-Range')==f'bytes {begin}-{end}/82377136',('unexpected Content-Range',headers)
        data=r.read(end-begin+2);assert len(data)==end-begin+1
    p=a.out/label;p.write_bytes(data)
    log.append(dict(label=label,begin=begin,end=end,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),headers=headers))
    return data
size=82377136;tail=fetch(size-65557,size-1,'zip_tail.bin');off=tail.rfind(b'PK\x05\x06');assert off>=0
sig,disk,cd_disk,n_disk,n_total,cd_len,cd_offset,comment=struct.unpack_from('<4s4H2LH',tail,off)
assert disk==cd_disk==0 and n_disk==n_total and cd_offset+cd_len<=size
if cd_offset>=size-len(tail):cd=tail[cd_offset-(size-len(tail)):cd_offset-(size-len(tail))+cd_len]
else:cd=fetch(cd_offset,cd_offset+cd_len-1,'zip_central_directory.bin')
entries=[];i=0
while i<len(cd):
    fields=struct.unpack_from('<4s6H3L5H2L',cd,i);assert fields[0]==b'PK\x01\x02'
    (_,made,need,flags,method,tm,dt,crc,compressed,uncompressed,nlen,xlen,clen,ds,ia,ea,local)=fields
    raw=cd[i+46:i+46+nlen];name=raw.decode('utf8' if flags&2048 else 'gb18030',errors='replace')
    entries.append(dict(name=name,flags=flags,method=method,crc32=crc,compressed_bytes=compressed,uncompressed_bytes=uncompressed,local_offset=local));i+=46+nlen+xlen+clen
assert len(entries)==n_total
(a.out/'zip_members.json').write_text(json.dumps(entries,indent=2,ensure_ascii=False))
for name in a.member:
    e=next(e for e in entries if e['name']==name)
    assert Path(name).suffix.lower() in ('.pdf','.txt','.md','.html','.htm','.ini','.xml','.json','.rtf'), 'document only'
    assert not e['flags']&1 and e['compressed_bytes']<8*1024*1024 and e['uncompressed_bytes']<32*1024*1024
    local=e['local_offset'];head=fetch(local,local+29,'member_header_'+str(local)+'.bin');h=struct.unpack('<4s5H3L2H',head);assert h[0]==b'PK\x03\x04'
    begin=local+30+h[-2]+h[-1];compressed=fetch(begin,begin+e['compressed_bytes']-1,'member_compressed_'+str(local)+'.bin')
    data=zlib.decompress(compressed,-15) if e['method']==8 else compressed if e['method']==0 else None
    assert data is not None and len(data)==e['uncompressed_bytes'] and zlib.crc32(data)==e['crc32']
    path=a.out/Path(name).name;path.write_bytes(data);e['extracted_sha256']=hashlib.sha256(data).hexdigest();e['saved_as']=str(path)
(a.out/'range_manifest.json').write_text(json.dumps(dict(url=URL,archive_bytes=size,central_directory_offset=cd_offset,central_directory_bytes=cd_len,members=entries,requests=log,total_downloaded_bytes=sum(x['bytes'] for x in log)),indent=2,ensure_ascii=False))
print(json.dumps(dict(entries=entries,total_downloaded_bytes=sum(x['bytes'] for x in log)),indent=2,ensure_ascii=False))
