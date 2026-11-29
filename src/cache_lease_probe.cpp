// Exercise real BankCache/ReadResultLease ownership, independently of timing.
#include "hbf_eventlab/runtime/bank_cache.hpp"
#include <iostream>
#include <optional>
using namespace hbf_eventlab;
int main(){try{
 BankCache c;const PhysicalNandAddress a{0,0,0,0,0,0},b{0,0,0,0,1,0},next{0,0,0,0,2,0},other{0,0,1,0,0,0};
 PageData da{},db{},dc{};for(unsigned i=0;i<da.size();++i){da[i]=DataToken{100+i};db[i]=DataToken{200+i};dc[i]=DataToken{300+i};}
 auto fa=c.begin_fill(a,&da).value();c.finish_fill(fa);auto pa=c.pin(a);auto a64=a;a64.byte_offset=64;auto pa2=c.pin(a64);
 auto fb=c.begin_fill(b,&db).value();c.finish_fill(fb);auto pb=c.pin(b);
 auto emit=[&](const char* phase,bool blocked){std::cout<<"{\"phase\":\""<<phase<<"\",\"protected\":"<<c.protected_slots()<<",\"fillable\":"<<c.can_fill(bank_of(a))<<",\"blocked\":"<<blocked<<",\"a_visible\":"<<c.contains(a)<<",\"a2\":"<<(pa2?pa2->load().value:0)<<",\"b\":"<<pb->load().value<<"}\n";};
 emit("both-pinned",!c.begin_fill(next,&dc));
 pa.reset();emit("one-of-two-released",!c.begin_fill(next,&dc));
 c.invalidate_page(a);emit("invalidated-still-pinned",!c.begin_fill(next,&dc));
 pa2.reset();emit("last-reference-released",false);
 auto fn=c.begin_fill(next,&dc).value();auto pn=std::optional<ReadResultLease>{c.pin_fill(fn,0)};
 bool premature=false;try{(void)pn->load();}catch(const std::logic_error&){premature=true;}
 bool stale=false;try{c.finish_fill(fa);}catch(const std::logic_error&){stale=true;}
 c.finish_fill(fn);emit("reused-with-live-pin",!c.begin_fill(a,&da));
 auto fd=c.begin_fill(other,&da).value();c.finish_fill(fd);auto pd=c.pin(other);
 std::cout<<"{\"phase\":\"independent-bank\",\"protected\":"<<c.protected_slots()<<",\"other\":"<<pd->load().value<<",\"replacement\":"<<pn->load().value<<",\"old_b\":"<<pb->load().value<<",\"premature_rejected\":"<<premature<<",\"stale_rejected\":"<<stale<<"}\n";
 c.invalidate_all();std::cout<<"{\"phase\":\"invalidate-all\",\"protected\":"<<c.protected_slots()<<",\"replacement\":"<<pn->load().value<<",\"old_b\":"<<pb->load().value<<",\"other\":"<<pd->load().value<<"}\n";
 pn.reset();pb.reset();pd.reset();std::cout<<"{\"phase\":\"drained\",\"protected\":"<<c.protected_slots()<<",\"filling\":"<<c.filling_slots()<<",\"bytes\":"<<c.used_bytes()<<"}\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
