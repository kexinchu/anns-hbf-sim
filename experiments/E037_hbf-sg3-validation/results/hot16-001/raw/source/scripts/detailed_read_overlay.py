"""Extend the pinned EventLab path. All new behavior is opt-in.

Each read command retains its complete range in a pinned cache page and then in
one byte-charged egress entry, until delivery. No parallel timing model.
"""
inc = 'include/hbf_eventlab/'
host = 'src/host/host_driver.cpp'
device = 'src/runtime/device_driver.cpp'
read = 'src/runtime/read_path.cpp'
execution = 'src/architecture/execution_configuration.cpp'
edit(inc+'architecture/execution_configuration.hpp', 'struct ExecutionConfiguration {',
     '''struct ExecutionConfiguration {
    bool enable_read_burst=false;
    std::function<void(ChannelId,std::uint64_t,std::uint32_t,DataToken,Tick)> beat_observer;''')
edit(execution, '''    if(d.capabilities().read_burst)
        throw std::invalid_argument("device.capabilities.read_burst: current DeviceDriver supports only 64B reads");''',
     '''    if(d.capabilities().read_burst!=enable_read_burst)
        throw std::invalid_argument("device.capabilities.read_burst requires the explicit read burst execution profile");
    if(enable_read_burst && buffers.egress.payload_bytes<dlu_bytes)
        throw std::invalid_argument("burst egress must hold one 4096B response");''')
edit(execution, 'const auto response=ucie.transfer(host_unit_bytes,',
     'const auto response=ucie.transfer(enable_read_burst?dlu_bytes:host_unit_bytes,')
edit(inc+'common/host_protocol.hpp', '#include <optional>', '#include <optional>\n#include <vector>')
edit(inc+'common/host_protocol.hpp', '    std::uint8_t user_info = 0; // RUSER[8:6], interpreted according to status.',
     '''    std::uint8_t user_info = 0; // RUSER[8:6], interpreted according to status.
    std::vector<DataToken> tail{}; // data is beat zero, tail holds subsequent observations.''')

# The actual storage, including the cache lease, supports indexed beat accesses.
storage = inc+'interfaces/read_result_storage.hpp'
edit(storage,'    virtual DataToken load(ReadResultId) const = 0;',
     '''    virtual DataToken load(ReadResultId) const = 0;
    virtual DataToken beat(ReadResultId id,std::size_t i) const {
        if(i) throw std::logic_error("single-beat result storage");
        return load(id);
    }
    virtual void store_beat(ReadResultId id,std::size_t i,DataToken value) {
        if(i) throw std::logic_error("single-beat result storage");
        store(id,value);
    }''')
edit(storage, '    DataToken load() const { return store_->load(id_); }',
     '''    DataToken load() const { return store_->load(id_); }
    DataToken beat(std::size_t i) const { return store_->beat(id_,i); }
    void store_beat(std::size_t i,DataToken token) { store_->store_beat(id_,i,token); }''')
edit(inc+'runtime/bank_cache.hpp', '    DataToken load(ReadResultId) const override;',
     '''    DataToken load(ReadResultId) const override;
    DataToken beat(ReadResultId id,std::size_t i) const override {
        const auto& r=refs_.at(id); const auto& s=get(r.slot);
        if(s.filling) throw std::logic_error("Cache fill not finished");
        return s.data.at(r.fragment+i);
    }''')
link = inc+'runtime/link_buffers.hpp'
edit(link,'    std::optional<ReadResultId> reserve_metadata(ChannelId ch) { return allocate(ch,0); }',
     '''    std::optional<ReadResultId> reserve_metadata(ChannelId ch) { return allocate(ch,0); }
    std::optional<ReadResultId> reserve_read(ChannelId ch,std::size_t bytes) { return allocate(ch,bytes); }
    void store_beat(ReadResultId id,std::size_t i,DataToken value) override {
        auto& e=entries_.at(id);
        if(i>=e.bytes/host_unit_bytes) throw std::logic_error("egress range exceeds allocation");
        if(!i) return store(id,value);
        if(i!=e.tail.size()+1) throw std::logic_error("unordered egress copy");
        e.tail.push_back(value);
    }
    DataToken beat(ReadResultId id,std::size_t i) const override {
        return i?entries_.at(id).tail.at(i-1):load(id);
    }''')
edit(link,'std::optional<DataToken> data; };','std::optional<DataToken> data; std::vector<DataToken> tail{}; };')

# Guard donor ReadPath's direct single-beat API. The opt-in DeviceDriver uses
# issue_reserved with an addressed cache lease, including on cold fills.
edit(inc+'runtime/read_path.hpp','    ~ReadPath();',
     '''    ~ReadPath();
    void enable_cache_bursts() { cache_bursts_=true; }
private:
    bool cache_bursts_=false;
public:''')
edit(device,'    if(nand_policy_) config_.nand_scheduler="custom";',
     '    if(config_.enable_read_burst) reads_.enable_cache_bursts();\n    if(nand_policy_) config_.nand_scheduler="custom";')
edit(read,'if (cmd.size_bytes!=host_unit_bytes) throw', 'if (!cache_bursts_ && cmd.size_bytes!=host_unit_bytes) throw')
edit(read,'            if (cmd.read_group) throw',
     '''            if (cmd.size_bytes>host_unit_bytes)
                throw std::invalid_argument("burst reads require quiescent initialized pages");
            if (cmd.read_group) throw''')
edit(read,'    destination.store(p.result->load());',
     '''    for(std::size_t i=0;i<p.command.size_bytes/host_unit_bytes;++i)
        destination.store_beat(i,p.result->beat(i));''')
edit(read,'    return ReadResponse{ch,id,p.response->status,p.result?std::optional<DataToken>{p.result->load()}:std::nullopt,p.response->restriction,p.response->corrected,p.response->user_info};',
     '''    ReadResponse value{ch,id,p.response->status,p.result?std::optional<DataToken>{p.result->load()}:std::nullopt,p.response->restriction,p.response->corrected,p.response->user_info};
    if(p.result) for(std::size_t i=1;i<p.command.size_bytes/host_unit_bytes;++i)
        value.tail.push_back(p.result->beat(i));
    return value;''')
edit(read,'''            out.push_back({item.first.first,item.first.second,p.response->status,
                p.result?std::optional<DataToken>{p.result->load()}:std::nullopt,p.response->restriction,p.response->corrected,p.response->user_info});''',
     '''            out.push_back(*response(item.first.first,item.first.second));''')
edit(device,'if((cmd.op==Op::Read && cmd.size_bytes!=host_unit_bytes) ||',
     '''if(cmd.op==Op::Read && cmd.size_bytes!=host_unit_bytes && config_.enable_read_burst)
        (void)inspect_command(cmd,description_); // reject malformed bursts before handoff
    if((cmd.op==Op::Read && cmd.size_bytes!=host_unit_bytes && !config_.enable_read_burst) ||''')
edit(device,'slot=egress_.reserve(ch); if(!slot) continue;', 'slot=egress_.reserve_read(ch,cmd.size_bytes); if(!slot) continue;')
edit(device,'reads_.response(ch,cmd.id)->data?host_unit_bytes:0;', 'reads_.response(ch,cmd.id)->data?cmd.size_bytes:0;')
edit(device, '    schedule(after(serialized,config_.ucie.overhead.response_fixed_latency),EventPhase::Completion,[this,id]{deliver(id);});',
     '''    // Cumulative rounding gives exactly one transfer(payload) per response.
    // Observe individual wire beats, then deliver the single terminal response.
    if(config_.beat_observer && t.input.command.op==Op::Read && t.egress_in_path) {
        for(std::uint32_t i=0;i<t.input.command.size_bytes/host_unit_bytes;++i) {
            const auto prefix=config_.ucie.transfer((i+1)*host_unit_bytes,config_.ucie.overhead.response_control_bytes);
            const auto arrived=after(after(events_.now(),prefix),config_.ucie.overhead.response_fixed_latency);
            schedule(arrived,EventPhase::Completion,[this,id,ch,i] {
                const auto& tx=transactions_.at(id);
                if(!tx.reset_invalidated) config_.beat_observer(ch,id,i,egress_.beat(*tx.egress,i),events_.now());
            });
        }
    }
    schedule(after(serialized,config_.ucie.overhead.response_fixed_latency),EventPhase::Completion,[this,id]{deliver(id);});''')
edit(device,'if(auto* read=std::get_if<ReadResponse>(&response.response))read->data.reset();',
     'if(auto* read=std::get_if<ReadResponse>(&response.response)){read->data.reset();read->tail.clear();}')
edit(device,'    ++stats_.senses; emit("sense-issue",ch,ticket,operation->physical);',
     '''    if(config_.beat_observer) emit("sense-attempt",ch,tx.id.value,operation->physical);
            ++stats_.senses; emit("sense-issue",ch,ticket,operation->physical);''')

# Host explicitly requests a single legal contiguous burst per *input* range.
# No joining adjacent requests and no coalescing in Fragment64 mode.
edit(inc+'host/workload.hpp', '    Tick pending_retry_delay{1000000};',
     '''    bool read_burst=false, bound_read_ids=false;
    Tick pending_retry_delay{1000000};''')
edit('src/host/host_input.cpp', '        PreparedRequest item{r,splitter_.split(r)};',
     '''        PreparedRequest item{r,splitter_.split(r)};
        if(config_.read_burst && r.op==Op::Read) {
            const auto a=item.fragments.front().address;
            if(r.bytes>dlu_bytes || a.local.value%dlu_bytes+r.bytes>dlu_bytes ||
               r.address.value%dlu_bytes+r.bytes>dlu_bytes)
                throw std::invalid_argument("read burst crosses a page");
            for(std::size_t i=0;i<item.fragments.size();++i) {
                const auto b=item.fragments[i].address;
                if(b.channel!=a.channel || b.local.value!=a.local.value+i*host_unit_bytes)
                    throw std::invalid_argument("read burst requires contiguous local addresses");
            }
        }''')
edit('src/host/host_input.cpp','''            } else {
                const auto unit=add_unit(r.op,{f},content,r.group);''',
     '''            } else if(r.op==Op::Read && config_.read_burst) {
                if(&f==&item.fragments.back())
                    tails[{r.id,f.address.channel}]=add_unit(Op::Read,item.fragments,{},r.group);
            } else {
                const auto unit=add_unit(r.op,{f},content,r.group);''')
header = inc+'host/host_driver.hpp'
edit(header, 'std::uint8_t retry_stage = 0;', '''std::uint8_t retry_stage = 0;
    GlobalRequestId parent{}; GlobalByteAddress global{};
    TransferAttemptId attempt{}; std::uint16_t axi=0;''')
edit(header, '        std::optional<CommandId> command;',
     '        std::optional<CommandId> command;\n        TransferAttemptId transfer{}; std::uint16_t axi=0;')
edit(header,'        std::set<SendUnitId> queue;', '        std::set<SendUnitId> queue;\n        std::set<std::uint16_t> busy_read_ids;\n        std::map<GlobalRequestId,std::set<std::uint16_t>> used_read_ids;\n        std::uint16_t next_read_id=0;')
edit(host,'    c.validate();',
     '''    c.validate();
    if(c.read_burst && !p.description().capabilities().read_burst)
        throw std::invalid_argument("read burst unsupported by profile");
''')
edit(host,'u.op,u.read_retry_stage});','u.op,u.read_retry_stage,u.fragments.front().parent,u.fragments.front().global,u.transfer,u.axi});')
edit(host,'        const auto command=*u.command;',
     '''        const auto command=*u.command;
        if(config_.bound_read_ids && u.op==Op::Read) {
            if(channel.busy_read_ids.size()>=port_.description().configuration().mocs_selected)
                break; // receive() wakes the pump
            // Search the entire 14-bit pool, avoiding both live IDs and
            // previously retired fragments from this same logical request.
            auto& used=channel.used_read_ids[f.parent];
            std::uint32_t n=0;
            for(;n<16384;++n) {
                const auto id=static_cast<std::uint16_t>((channel.next_read_id+n)%16384);
                if(!channel.busy_read_ids.count(id) && !used.count(id)) {u.axi=id;break;}
            }
            if(n==16384) break;
        }''')
edit(host,'*64),0,u.hint,u.group,u.read_retry_stage}', '*64),u.axi,u.hint,u.group,u.read_retry_stage}')
edit(host,'        attempts_.emplace(command,Attempt{chosen,*handoff.attempt});',
     '''        u.transfer=*handoff.attempt;
        if(config_.bound_read_ids && u.op==Op::Read) {
            if(!channel.busy_read_ids.insert(u.axi).second || !channel.used_read_ids[f.parent].insert(u.axi).second)
                throw std::logic_error("read AXI ID already in flight or reused in request");
            channel.next_read_id=(u.axi+1)%16384;
        }
        attempts_.emplace(command,Attempt{chosen,*handoff.attempt});''')
edit(host,'    emit("response",u,id);',
     '''    emit("response",u,id);
    if(config_.bound_read_ids && u.op==Op::Read) {
        auto& ch=channels_[block.channel];
        if(!ch.busy_read_ids.erase(u.axi)) throw std::logic_error("read AXI ID released twice");
        const auto parent=u.fragments.front().parent;
        if(!results_.at(parent).remaining) ch.used_read_ids.erase(parent);
    }''')
edit(host,'''        if(success&&request.expected_content)success=rr.data==token_for(*request.expected_content,u.fragments.front().global);
        if (success && read_sector_) {
            success = rr.data.has_value();
            if (success) read_sector_(request.id, u.fragments.front().global, *rr.data);
        }''',
     '''        if(success && rr.tail.size()+1!=u.fragments.size())
            throw std::logic_error("short/long read response");
        const auto token=[&](std::size_t i){return i?rr.tail.at(i-1):*rr.data;};
        if(success && request.expected_content) for(std::size_t i=0;i<u.fragments.size();++i)
            if(token(i)!=token_for(*request.expected_content,u.fragments[i].global)) success=false;
        if(success && read_sector_) for(std::size_t i=0;i<u.fragments.size();++i)
            read_sector_(request.id,u.fragments[i].global,token(i));''')
edit(host,'            finish_work(u.fragments.front().id,success,reason);',
     '            for(const auto& f:u.fragments)finish_work(f.id,success,reason);')
