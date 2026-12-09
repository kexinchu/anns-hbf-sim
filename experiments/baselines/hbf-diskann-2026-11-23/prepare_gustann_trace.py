from pathlib import Path
p=Path('gustann/src/io/mem_io.cpp')
s=p.read_text()
backup=p.with_suffix('.cpp.pristine')
if backup.exists():s=backup.read_text()
else:backup.write_text(s)
s=s.replace('#include <cstdio>','#include <cstdio>\n#include <fstream>\n#include <mutex>\n#include <chrono>')
marker='void submit_task(const std::vector<IoRequest>& pages, int, int) override {'
assert s.count(marker)==1
s=s.replace(marker,'''void submit_task(const std::vector<IoRequest>& pages, int thread_id, int ctx_id) override {
      if(const char* path=getenv("GUSTANN_TRACE")) {
        static std::mutex trace_mutex;
        std::lock_guard<std::mutex> lock(trace_mutex);
        std::ofstream f(path,std::ios::binary|std::ios::app);
        uint64_t t=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        uint32_t count=pages.size();
        f.write((char*)&t,8);f.write((char*)&ctx_id,4);f.write((char*)&count,4);
        for(auto [block,dst]:pages) {uint32_t v=block;f.write((char*)&v,4);}
      }
''')
p.write_text(s)
p=Path('gustann/src/hyd_task_runner.cu')
s=p.read_text();backup=p.with_suffix('.cu.pristine')
if backup.exists():s=backup.read_text()
else:backup.write_text(s)
s='#include <fstream>\n#include <chrono>\n'+s
marker='void TaskRunner::init_query(const float* qdata, int _qcnt, int* _nns, float* _dis, int *_found_cnt, int *_start_pt) {'
assert s.count(marker)==1
s=s.replace(marker,marker+'''
    if(const char* path=getenv("GUSTANN_TRACE")) {
      // This experiment fixes T=1,C=1: one serialized request context.
      std::ofstream f(path,std::ios::binary|std::ios::app);
      uint64_t t=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
      uint32_t ctx=0,count=0xffffffffu,qcnt=_qcnt;
      f.write((char*)&t,8);f.write((char*)&ctx,4);f.write((char*)&count,4);f.write((char*)&qcnt,4);
    }
''')
p.write_text(s)
