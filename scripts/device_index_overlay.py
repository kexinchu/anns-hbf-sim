"""Ordered stage directories: change host execution work, never simulated scheduling."""
edit('include/hbf_eventlab/runtime/device_driver.hpp','#include <variant>','#include <variant>\n#include <array>')
edit('include/hbf_eventlab/runtime/device_driver.hpp','        std::set<std::uint64_t> transactions;', '        std::array<std::map<std::uint64_t,Transaction*>,6> stages;\n        std::set<std::uint64_t> transactions;')
edit('include/hbf_eventlab/runtime/device_driver.hpp','    void pump(ChannelId);', '''    void set_stage(Transaction& t,Stage next) {
        auto& c=*channels_[t.input.command.address.channel];
        auto& old=c.stages[static_cast<unsigned>(t.stage)];
        if(old.erase(t.id.value)!=1)throw std::logic_error("missing device stage entry");
        t.stage=next;
        if(!c.stages[static_cast<unsigned>(next)].emplace(t.id.value,&t).second)
            throw std::logic_error("duplicate device stage entry");
    }
    const std::map<std::uint64_t,Transaction*>& stage_transactions(ChannelId,Stage) const;
    void pump(ChannelId);''')
edit('src/runtime/device_driver.cpp','    channel.transactions.insert(id.value);', '    channel.transactions.insert(id.value);\n    channel.stages[static_cast<unsigned>(Stage::Link)].emplace(id.value,&transactions_.at(id.value));')
for stage in ['Ingress','Accepted','Egress','ResponseLink','Feedback']:
 edit('src/runtime/device_driver.cpp','t.stage=Stage::'+stage+';', 'set_stage(t,Stage::'+stage+');')
edit('src/runtime/device_driver.cpp','        transactions_.erase(id);', '''        if(channels_[ch]->stages[static_cast<unsigned>(Stage::Feedback)].erase(id)!=1)
            throw std::logic_error("missing feedback stage entry");
        transactions_.erase(id);''')
# Advance before mutation of the current element; retain ascending attempt-ID order.
for signature,stage in [('void DeviceDriver::pump(ChannelId ch) {','Ingress'),('void DeviceDriver::queue_responses(ChannelId ch) {','Accepted'),('void DeviceDriver::start_response(ChannelId ch) {','Egress')]:
 path=dst/'src/runtime/device_driver.cpp';s=path.read_text();begin=s.index(signature);end=s.index('\n}',begin)
 block=s[begin:end];old='for(const auto identity:channels_[ch]->transactions) {\n        '
 assert block.count(old)>=1
 marker=block.index(old);tail=block[marker:]
 # First stage-filtered loop in each function, including pointer lookup.
 import re
 pattern=re.escape(old)+r'(const auto&|auto&) t=transactions_\.at\(identity\);'
 replacement='const auto& '+stage.lower()+'_directory=stage_transactions(ch,Stage::'+stage+');\n    for(auto it='+stage.lower()+'_directory.begin(), end='+stage.lower()+'_directory.end();it!=end;) {\n        auto& t=*it++->second;'
 revised,n=re.subn(pattern,replacement,tail,count=1);assert n==1
 block=block[:marker]+revised;s=s[:begin]+block+s[end:];path.write_text(s)
# Accepted read candidates retain live eligibility/probe checks, including sleepers
# that may have become terminal. Only the already-tested stage predicate is indexed.
path=dst/'src/runtime/device_driver.cpp';s=path.read_text()
old='for(const auto identity:channels_[ch]->transactions) {\n        auto& t=transactions_.at(identity);'
assert s.count(old)==1
s=s.replace(old,'const auto& accepted_directory=stage_transactions(ch,Stage::Accepted);\n    for(auto it=accepted_directory.begin(), end=accepted_directory.end();it!=end;) {\n        auto& t=*it++->second;')
old='for(const auto identity:channels_[ch]->transactions) {\n            auto& t=transactions_.at(identity);'
assert s.count(old)==1
s=s.replace(old,'const auto& accepted_directory=stage_transactions(ch,Stage::Accepted);\n        for(auto it=accepted_directory.begin(), end=accepted_directory.end();it!=end;) {\n            auto& t=*it++->second;')
path.write_text(s)
edit('src/runtime/device_driver.cpp','DeviceActivity DeviceDriver::activity() const {', '''DeviceActivity DeviceDriver::activity() const {
#ifdef HBF_DEVICE_INDEX_ORACLE
    for(ChannelId ch=0;ch<channels_.size();++ch)
        for(unsigned stage=0;stage<6;++stage)(void)stage_transactions(ch,static_cast<Stage>(stage));
#endif''')
# The original predicate is retained verbatim as a CHECK oracle. Probe is const;
# a Ready probe already supplies the same physical address that inspect returns.
path=dst/'src/runtime/device_driver.cpp';s=path.read_text()
begin=s.index('bool DeviceDriver::prior_sense(');end=s.index('\nvoid DeviceDriver::execute_media',begin)
original=s[begin:end];body=original[original.index('{')+1:original.rfind('}')]
optimized=body.replace('for(auto identity:channels_[bank.channel]->transactions) {\n        const auto& older=transactions_.at(identity);','for(const auto& [identity,pointer]:stage_transactions(bank.channel,Stage::Accepted)) {\n        const auto& older=*pointer;').replace('bank_of(capacity_.inspect(older.input.command.address))','bank_of(p.target?*p.target:capacity_.inspect(older.input.command.address))')
assert optimized!=body
replacement=original[:original.index('{')+1]+'\n    auto indexed=[&]() -> bool {'+optimized+'\n    };\n    const bool result=indexed();\n#ifdef HBF_DEVICE_INDEX_ORACLE\n    auto scan=[&]() -> bool {'+body+'\n    };\n    if(result!=scan())throw std::logic_error("prior-sense differential mismatch");\n#endif\n    return result;\n}\n'
path.write_text(s[:begin]+replacement+s[end:])

# Keep CHECK-only implementation out of the header: PUBLIC users need no macro.
edit('src/runtime/device_driver.cpp','namespace hbf_eventlab {',
 'namespace hbf_eventlab {\nconst std::map<std::uint64_t,DeviceDriver::Transaction*>& DeviceDriver::stage_transactions(ChannelId ch,Stage stage) const {\n        const auto& indexed=channels_[ch]->stages[static_cast<unsigned>(stage)];\n#ifdef HBF_DEVICE_INDEX_ORACLE\n        // Original transaction-ID set and index are both strictly ordered.\n        // Check every matching source entry without allocating an expected map.\n        auto observed=indexed.begin();\n        for(auto id:channels_[ch]->transactions) {\n            const auto& t=transactions_.at(id);\n            if(t.stage!=stage)continue;\n            if(observed==indexed.end())throw std::logic_error("device stage scan mismatch");\n            if(observed->first!=id||observed->second!=&t)throw std::logic_error("device stage identity mismatch");\n            ++observed;\n        }\n        if(observed!=indexed.end())throw std::logic_error("device stage scan mismatch");\n#endif\n        return indexed;\n    }\n')

# Memoize const ReadPath probes only within one candidate-collection pass.
# Wait registration only queues callbacks; no callback executes during this pass.
# Terminal settlement/cache service can mutate read state, so invalidate first.
# Rebuild after each media commit. CHECK keeps fresh original probes as oracle.
edit('include/hbf_eventlab/runtime/device_driver.hpp',
 'bool prior_sense(const Transaction&,BankKey) const;',
 'bool prior_sense(const Transaction&,BankKey,std::map<std::uint64_t,ReadProbe>&) const;')
edit('src/runtime/device_driver.cpp',
 'bool DeviceDriver::prior_sense(const Transaction& t,BankKey bank) const {',
 'bool DeviceDriver::prior_sense(const Transaction& t,BankKey bank,std::map<std::uint64_t,ReadProbe>& probes) const {')
p=dst/'src/runtime/device_driver.cpp';s=p.read_text()
begin=s.index('bool DeviceDriver::prior_sense(');end=s.index('#ifdef HBF_DEVICE_INDEX_ORACLE',begin)
part=s[begin:end];old='const auto p=reads_.probe(*older.read,false);';assert part.count(old)==1
part=part.replace(old,'''auto probe_it=probes.find(identity);
        if(probe_it==probes.end())probe_it=probes.emplace(identity,reads_.probe(*older.read,false)).first;
        const auto& p=probe_it->second;''')
p.write_text(s[:begin]+part+s[end:])
edit('src/runtime/device_driver.cpp','        std::vector<Choice> choices;',
 '        std::vector<Choice> choices;\n        std::map<std::uint64_t,ReadProbe> prior_probes;')
edit('src/runtime/device_driver.cpp',
 'if(p.state==ProbeState::Terminal) { reads_.resolve_terminal(*t.read); continue; }',
 'if(p.state==ProbeState::Terminal) { prior_probes.clear(); reads_.resolve_terminal(*t.read); continue; }')
edit('src/runtime/device_driver.cpp',
 'if(cache_.contains(*p.target)) { try_cache(t); continue; }',
 'if(cache_.contains(*p.target)) { prior_probes.clear(); try_cache(t); continue; }')
edit('src/runtime/device_driver.cpp','if(prior_sense(t,bank))', 'if(prior_sense(t,bank,prior_probes))')

# A boolean ordering verdict can conceal a corrupt memo field in the same bank.
# CHECK validates every reused value, independently of the ordering decision.
edit('src/runtime/device_driver.cpp','        const auto& p=probe_it->second;', '''        const auto& p=probe_it->second;
#ifdef HBF_DEVICE_INDEX_ORACLE
        const auto fresh=reads_.probe(*older.read,false);
        auto address_key=[](const PhysicalNandAddress& a) {
            return std::tie(a.channel,a.die,a.bank,a.block,a.page,a.byte_offset);
        };
        bool same=p.state==fresh.state && p.target.has_value()==fresh.target.has_value()
            && p.waits.size()==fresh.waits.size();
        if(same && p.target) same=address_key(*p.target)==address_key(*fresh.target);
        if(same) for(std::size_t i=0;i<p.waits.size();++i)
            if(p.waits[i]<fresh.waits[i] || fresh.waits[i]<p.waits[i]) {same=false;break;}
        if(!same)throw std::logic_error("prior-probe field differential mismatch");
#endif''')

# CHECK still validates every source ID on every call. A monotone merge avoids
# a logarithmic global-map lookup for each already-sorted channel ID.
edit('src/runtime/device_driver.cpp', '''        auto observed=indexed.begin();
        for(auto id:channels_[ch]->transactions) {
            const auto& t=transactions_.at(id);''', '''        auto observed=indexed.begin();
        const auto& ids=channels_[ch]->transactions;
        auto source=ids.empty()?transactions_.end():transactions_.lower_bound(*ids.begin());
        for(auto id:ids) {
            while(source!=transactions_.end() && source->first<id)++source;
            if(source==transactions_.end() || source->first!=id)
                throw std::logic_error("device source identity mismatch");
            const auto& t=source->second;''')
