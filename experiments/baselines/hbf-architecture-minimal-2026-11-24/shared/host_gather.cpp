#include <cstdint>
#include <cstring>
#include <omp.h>

// Exact full 4KiB pages. Consecutive requests are copied as runs; other requests
// remain individual memcpy operations. Caller owns bounded pinned destination.
extern "C" int gather_pages(const void* source, int64_t source_pages,
                            const int64_t* pages, int64_t count,
                            void* destination, int workers) {
  if (!source || !pages || !destination || count < 0 || source_pages < 0 || workers < 1 || workers > 6) return -1;
  for (int64_t i=0;i<count;++i) if (pages[i]<0 || pages[i]>=source_pages) return -2;
  const auto* src=static_cast<const unsigned char*>(source);
  auto* dst=static_cast<unsigned char*>(destination);
  #pragma omp parallel num_threads(workers)
  {
    int t=omp_get_thread_num(), nt=omp_get_num_threads();
    int64_t first=count*t/nt,last=count*(t+1)/nt;
    for (int64_t i=first;i<last;) {
      int64_t end=i+1;
      while (end<last && pages[end]==pages[end-1]+1) ++end;
      std::memcpy(dst+i*4096,src+pages[i]*4096,(end-i)*4096);
      i=end;
    }
  }
  return 0;
}
