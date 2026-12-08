"""Exact ordered directories for the donor's pending/ready read predicates."""
edit('include/hbf_eventlab/runtime/device_driver.hpp','        std::array<std::map<std::uint64_t,Transaction*>,6> stages;', '        std::array<std::map<std::uint64_t,Transaction*>,6> stages;\n        std::array<std::map<std::uint64_t,Transaction*>,2> page_reads;')
edit('include/hbf_eventlab/runtime/device_driver.hpp','    void set_stage(Transaction& t,Stage next) {', '''    void refresh_page_read(Transaction& t) {
        auto& dirs=channels_[t.input.command.address.channel]->page_reads;
        const bool pending=t.stage==Stage::Accepted && t.read && !t.cache_pending;
        const bool ready=pending && t.released && !t.wait;
        for(unsigned i=0;i<2;++i) {
            if(i?ready:pending) dirs[i].insert_or_assign(t.id.value,&t);
            else dirs[i].erase(t.id.value);
        }
    }
    const std::map<std::uint64_t,Transaction*>& page_reads(ChannelId,bool) const;
    void set_stage(Transaction& t,Stage next) {''')
edit('include/hbf_eventlab/runtime/device_driver.hpp','throw std::logic_error("duplicate device stage entry");','throw std::logic_error("duplicate device stage entry");\n        refresh_page_read(t);')
edit('src/runtime/device_driver.cpp','it->second.wait.reset(); request_pump(', 'it->second.wait.reset(); refresh_page_read(it->second); request_pump(')
edit('src/runtime/device_driver.cpp','''    });
}
bool DeviceDriver::admit''','''    });
    refresh_page_read(t);
}
bool DeviceDriver::admit''')
edit('src/runtime/device_driver.cpp','t->released=true; emit(', 't->released=true; refresh_page_read(*t); emit(')
p=dst/'src/runtime/device_driver.cpp';s=p.read_text()
for name in ('t','tx'):
 s=s.replace('notify_sense_order('+name+');','refresh_page_read('+name+'); notify_sense_order('+name+');')
# Only change candidate iteration, never the policy, predicates, or commit order.
b=s.index('void DeviceDriver::pump(');e=s.index('\nvoid DeviceDriver::notify_sense_order',b)
x=s[b:e];assert x.count('stage_transactions(ch,Stage::Accepted)')==1
s=s[:b]+x.replace('stage_transactions(ch,Stage::Accepted)','page_reads(ch,false)')+s[e:]
b=s.index('void DeviceDriver::execute_media(');e=s.index('\nvoid DeviceDriver::queue_responses',b)
x=s[b:e];assert x.count('stage_transactions(ch,Stage::Accepted)')==1
s=s[:b]+x.replace('stage_transactions(ch,Stage::Accepted)','page_reads(ch,true)')+s[e:]
s=s.replace('for(const auto& [identity,pointer]:stage_transactions(bank.channel,Stage::Accepted))','for(const auto& [identity,pointer]:page_reads(bank.channel,false))')
s+='''
namespace hbf_eventlab {
const std::map<std::uint64_t,DeviceDriver::Transaction*>& DeviceDriver::page_reads(ChannelId ch,bool ready) const {
    const auto& actual=channels_[ch]->page_reads[ready?1:0];
#ifdef HBF_PAGE_INDEX_ORACLE
    auto it=actual.begin();
    for(auto id:channels_[ch]->transactions) {
        const auto& t=transactions_.at(id);
        const bool include=t.stage==Stage::Accepted && t.read && !t.cache_pending && (!ready || (t.released&&!t.wait));
        if(!include)continue;
        if(it==actual.end() || it->first!=id || it->second!=&t)throw std::logic_error("page read index mismatch");
        ++it;
    }
    if(it!=actual.end())throw std::logic_error("page read index surplus");
#endif
    return actual;
}
}
'''
p.write_text(s)

# Completion is a state transition, not a reason to re-probe every pending read.
edit('include/hbf_eventlab/runtime/read_path.hpp','    ReadSubmission submit(const HostCommand&);', '''    void set_completion_observer(std::function<void(ChannelId,CommandId)> observer) { completion_observer_=std::move(observer); }
    ReadSubmission submit(const HostCommand&);''')
edit('include/hbf_eventlab/runtime/read_path.hpp','    std::map<CommandKey,Parent> parents_;', '    std::function<void(ChannelId,CommandId)> completion_observer_;\n    std::map<CommandKey,Parent> parents_;')
edit('src/runtime/read_path.cpp','    p.response=observation.result; p.result=std::move(data);', '    p.response=observation.result; p.result=std::move(data);\n    if(completion_observer_)completion_observer_(cmd.address.channel,cmd.id);')
edit('src/runtime/read_path.cpp','    p.response=result; p.result=std::move(data);', '    p.response=result; p.result=std::move(data);\n    if(completion_observer_)completion_observer_(p.command.address.channel,p.command.id);')
edit('include/hbf_eventlab/runtime/device_driver.hpp','        bool released=false,cache_pending=false,reset_invalidated=false;', '        bool released=false,cache_pending=false,reset_invalidated=false;\n        bool response_known=false;')
edit('include/hbf_eventlab/runtime/device_driver.hpp','std::array<std::map<std::uint64_t,Transaction*>,2> page_reads;', 'std::array<std::map<std::uint64_t,Transaction*>,3> page_reads;\n        std::map<std::uint64_t,Transaction*> response_reads,response_writes;')
edit('include/hbf_eventlab/runtime/device_driver.hpp','''        for(unsigned i=0;i<2;++i) {
            if(i?ready:pending)''','''        const bool cache_probe=pending && (!t.wait || t.response_known);
        for(unsigned i=0;i<3;++i) {
            if(i==2?cache_probe:(i?ready:pending))''')
edit('include/hbf_eventlab/runtime/device_driver.hpp','page_reads(ChannelId,bool) const;', 'page_reads(ChannelId,unsigned) const;')
edit('include/hbf_eventlab/runtime/device_driver.hpp','        t.stage=next;', '''        t.stage=next;
        if(next!=Stage::Accepted)c.response_reads.erase(t.id.value);
        if(next==Stage::Accepted && t.input.command.op==Op::Write)c.response_writes.insert_or_assign(t.id.value,&t);
        else c.response_writes.erase(t.id.value);''')
edit('src/runtime/device_driver.cpp','    writes_.set_cache_invalidator(', '''    reads_.set_completion_observer([this](ChannelId ch,CommandId id) {
        auto* t=find(ch,id);if(!t)throw std::logic_error("read completion without transaction");
        t->response_known=true;channels_[ch]->response_reads.insert_or_assign(t->id.value,t);refresh_page_read(*t);
    });
    writes_.set_cache_invalidator(''')
p=dst/'src/runtime/device_driver.cpp';s=p.read_text().replace('page_reads(ch,false);','page_reads(ch,2);',1)
s=s.replace('if(!reads_.candidate(ch,t.input.command.id) && !t.cache_pending) {','''#ifdef HBF_PAGE_INDEX_ORACLE
        if(t.response_known!=!reads_.candidate(ch,t.input.command.id))throw std::logic_error("read completion notification mismatch");
#endif
        if(t.response_known && !t.cache_pending) {''')
s=s.replace('DeviceDriver::page_reads(ChannelId ch,bool ready)', 'DeviceDriver::page_reads(ChannelId ch,unsigned kind)')
s=s.replace('page_reads[ready?1:0]', 'page_reads[kind]')
s=s.replace('&& (!ready || (t.released&&!t.wait))', '&& (kind==0 || (kind==1?(t.released&&!t.wait):(!t.wait||t.response_known)))')
b=s.index('void DeviceDriver::queue_responses(');e=s.index('\nvoid DeviceDriver::start_response',b)
part=s[b:e];needle='const auto& accepted_directory=stage_transactions(ch,Stage::Accepted);';assert part.count(needle)==1
part=part.replace(needle,'''// Merge by original transaction ID, preserving response/admission order.
    auto accepted_directory=channels_[ch]->response_reads;
    accepted_directory.insert(channels_[ch]->response_writes.begin(),channels_[ch]->response_writes.end());
#ifdef HBF_PAGE_INDEX_ORACLE
    for(const auto& [id,p]:stage_transactions(ch,Stage::Accepted)) {
        if(p->cache_pending)continue;
        bool deliverable=p->input.command.op==Op::Write?bool(writes_.response(ch,p->input.command.id)):bool(reads_.response(ch,p->input.command.id));
        if(deliverable&&!accepted_directory.count(id))throw std::logic_error("response directory omitted ready transaction");
    }
#endif''')
s=s[:b]+part+s[e:];p.write_text(s)
