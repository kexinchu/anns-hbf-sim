#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

// CPU movement/correctness replay only. Unknown, unrequested bytes are zero
// placeholders. This does NOT read flash or simulate its sensing/timing.
struct Fragment { uint64_t addr; uint32_t output; uint16_t length; };
static_assert(sizeof(Fragment)==16, "workspace ledger assumes 16-byte fragment");
template<unsigned Unit, unsigned Pieces>
int drain_units(const uint64_t* starts, const uint8_t* captured_records,
                uint32_t count, uint8_t* output, uint64_t* stats) {
  if (!count || uint64_t(count)*132 > UINT32_MAX) return 1;
  std::vector<Fragment> fragments;
  fragments.reserve(Pieces*count);
  for (uint32_t i=0; i<count; ++i) {
    if(starts[i]%4) return 3;
    for(uint32_t done=0;done<132;) {
      uint32_t length=std::min<uint32_t>(132-done,Unit-(starts[i]+done)%Unit);
      fragments.push_back({starts[i]+done,i*132+done,uint16_t(length)});
      done+=length;
    }
  }
  std::sort(fragments.begin(),fragments.end(),[](auto a,auto b){return a.addr<b.addr;});
  uint8_t page[Unit];
  uint64_t visits=0,delivered=0,page_visits=0,last_page=UINT64_MAX;
  for(size_t begin=0;begin<fragments.size();) {
    size_t end=begin+1;
    const auto key=fragments[begin].addr/Unit;
    while(end<fragments.size() && fragments[end].addr/Unit==key) ++end;
    const auto pagekey=fragments[begin].addr/4096;
    if(pagekey!=last_page) {++page_visits;last_page=pagekey;}
    memset(page,0,sizeof(page));
    for(size_t j=begin;j<end;++j) {
      const auto& f=fragments[j];
      if(j>begin && fragments[j-1].addr+fragments[j-1].length>f.addr) return 2;
      memcpy(page+f.addr%Unit,captured_records+f.output,f.length);
    }
    // Drain this complete staging page, retain only already-known useful bytes.
    // No other page is admitted until its useful fragments are copied.
    for(size_t j=begin;j<end;++j) {
      const auto& f=fragments[j];
      memcpy(output+f.output,page+f.addr%Unit,f.length);
      delivered+=f.length;
    }
    ++visits;begin=end;
  }
  stats[0]=visits;stats[1]=delivered;
  stats[2]=fragments.capacity()*sizeof(Fragment);
  stats[3]=sizeof(page);stats[4]=fragments.size();stats[5]=page_visits;
  return 0;
}
extern "C" int drain(const uint64_t* starts,const uint8_t* captured,uint32_t n,uint8_t* output,uint64_t* stats) {
  return drain_units<4096,2>(starts,captured,n,output,stats);
}
extern "C" int drain_sectors(const uint64_t* starts,const uint8_t* captured,uint32_t n,uint8_t* output,uint64_t* stats) {
  return drain_units<64,3>(starts,captured,n,output,stats);
}
