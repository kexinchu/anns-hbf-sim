#!/usr/bin/env python3
"""Optional process-local SQPOLL affinity/off controls; default unchanged."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'src/utils/linux_aligned_file_reader.cpp'
s=p.read_text()
old='#elif defined(USE_URING)\n#include "linux_aligned_file_reader.h"'
new=old+'\n#include <atomic>\n#include <sched.h>\n#include <cstdlib>\n#include <cstring>\n#include <sys/syscall.h>\n#include <fstream>'
assert s.count(old)==1;s=s.replace(old,new)
old='''    int ret = io_uring_queue_init(MAX_EVENTS, ioctx::ring, flag);
    if (ret != 0) {'''
new='''    int ret;
    const char *policy=std::getenv("BC_SQPOLL_POLICY");
    int assigned_cpu=-1;
    if (policy && std::strcmp(policy,"off")==0) {
      flag &= ~IORING_SETUP_SQPOLL;
      ret=io_uring_queue_init(MAX_EVENTS,ioctx::ring,flag);
    } else if (policy && std::strcmp(policy,"affinity")==0 && (flag & IORING_SETUP_SQPOLL)) {
      cpu_set_t allowed; CPU_ZERO(&allowed);
      if (sched_getaffinity(0,sizeof(allowed),&allowed)!=0) {LOG(ERROR)<<"sched_getaffinity failed";crash();}
      std::vector<int> cpus;
      for(int c=0;c<CPU_SETSIZE;++c) if(CPU_ISSET(c,&allowed)) cpus.push_back(c);
      if(cpus.empty()) {LOG(ERROR)<<"empty CPU mask";crash();}
      static std::atomic<uint64_t> next_cpu{0};
      assigned_cpu=cpus[next_cpu.fetch_add(1)%cpus.size()];
      io_uring_params params{};
      params.flags=flag|IORING_SETUP_SQ_AFF;
      params.sq_thread_cpu=assigned_cpu;
      ret=io_uring_queue_init_params(MAX_EVENTS,ioctx::ring,&params);
    } else if (!policy || std::strcmp(policy,"affinity")==0) {
      ret=io_uring_queue_init(MAX_EVENTS,ioctx::ring,flag);
    } else {LOG(ERROR)<<"Unknown BC_SQPOLL_POLICY: "<<policy;crash();}
    if(policy) {
      LOG(INFO)<<"BC_SQPOLL_POLICY="<<policy<<" creator_tid="<<syscall(SYS_gettid)
        <<" requested_flags="<<flag<<" assigned_sq_cpu="<<assigned_cpu<<" setup_rc="<<ret;
      if(ret==0) {
        std::ifstream fdinfo("/proc/self/fdinfo/"+std::to_string(ioctx::ring->ring_fd));
        std::string line;
        while(std::getline(fdinfo,line)) if(line.rfind("SqThread",0)==0) LOG(INFO)<<"BC_RING "<<line;
      }
    }
    if (ret != 0) {'''
assert s.count(old)==1;s=s.replace(old,new)
p.write_text(s)
print('Added optional SQPOLL policy with own-affinity-only assignment.')
