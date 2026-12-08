from pathlib import Path
import shutil,subprocess,os,hashlib,json
root=Path('/home/kec23008/bc-native-closedloop-20261123/pipeann')
report={}
for kind in ['timing','instrumented']:
 src=root/kind;dst=root/(kind+'-cqe-guard')
 assert not dst.exists()
 shutil.copytree(src,dst,ignore=shutil.ignore_patterns('.git','build','build-static','__pycache__'))
 f=dst/'src/utils/linux_aligned_file_reader.cpp';s=f.read_text();start=s.index('#elif defined(USE_URING)');end=s.index('\n#else\n#include "linux_aligned_file_reader.h"',start)
 part=s[start:end]
 old='  constexpr uint64_t kNoUserData = 0;'
 new='''  // Every search read completion must match the exact submitted request.
  // user_data associates blocking CQEs with requests independent of completion order.
  inline void bc_require_full_completion(const IORequest *req, int result) {
    if (unlikely(req == nullptr || result < 0 || static_cast<uint64_t>(result) != req->len)) {
      LOG(ERROR) << "BC_CQE_LENGTH_FAILURE result=" << result
                 << " expected=" << (req ? req->len : 0)
                 << " offset=" << (req ? req->offset : 0);
      crash();
    }
  }'''
 assert part.count(old)==1;part=part.replace(old,new)
 assert part.count('sqe->user_data = kNoUserData;')==1
 part=part.replace('sqe->user_data = kNoUserData;','sqe->user_data = reinterpret_cast<uint64_t>(&reqs[j]);')
 old='''        if (ret < 0 || cqe->res < 0) {
          fail = true;
          LOG(ERROR) << "Failed " << strerror(-ret) << " " << ring << " " << j << " " << reqs[j].buf << " "
                     << reqs[j].len << " " << reqs[j].offset;
          break;  // CQE broken.
        }
        io_uring_cqe_seen(ring, cqe);'''
 new='''        if (unlikely(ret < 0 || cqe == nullptr)) {
          LOG(ERROR) << "BC_CQE_WAIT_FAILURE ret=" << ret;
          crash();
        }
        bc_require_full_completion(reinterpret_cast<IORequest *>(cqe->user_data), cqe->res);
        io_uring_cqe_seen(ring, cqe);'''
 assert part.count(old)==1;part=part.replace(old,new)
 old='''    if (cqes[i]->res < 0) {
      LOG(ERROR) << "Failed " << strerror(-cqes[i]->res);
    }
    IORequest *req = (IORequest *) cqes[i]->user_data;'''
 new='''    IORequest *req = (IORequest *) cqes[i]->user_data;
    bc_require_full_completion(req, cqes[i]->res);'''
 assert part.count(old)==2;part=part.replace(old,new)
 f.write_text(s[:start]+part+s[end:])
 patch=subprocess.run(['diff','-u',str(src/'src/utils/linux_aligned_file_reader.cpp'),str(f)],capture_output=True,text=True)
 assert patch.returncode==1;(root/(kind+'-cqe-guard.patch')).write_text(patch.stdout)
 env=dict(os.environ,ADDITIONAL_DEFINITIONS='-DREAD_ONLY_TESTS -DNO_MAPPING',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
 with (root/(kind+'-cqe-guard-build.log')).open('w') as log:
  subprocess.run(['taskset','-c','16-23','cmake','-S',str(dst),'-B',str(dst/'build-static'),'-DIO_ENGINE=uring'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  subprocess.run(['taskset','-c','16-23','cmake','--build',str(dst/'build-static'),'--target','search_disk_index','-j4'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 exe=dst/'build-static/tests/search_disk_index';flags=(dst/'build-static/src/CMakeFiles/pipeann.dir/flags.make').read_text()
 assert '-DUSE_URING' in flags and '-DREAD_ONLY_TESTS' in flags and '-DNO_MAPPING' in flags
 report[kind]={'binary':str(exe),'sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),'patch_sha256':hashlib.sha256(patch.stdout.encode()).hexdigest(),'reader_sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
 (root/'CQE_GUARD_BUILD.json').write_text(json.dumps(report,indent=2)+'\n');print(kind,'BUILT',report[kind]['sha256'],flush=True)
