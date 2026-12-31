"""Materialize a reviewable overlay. Never edit pinned vendor. Fail on changed anchors."""
import pathlib,shutil,sys
src,dst=map(pathlib.Path,sys.argv[1:3]);shutil.copytree(src,dst,dirs_exist_ok=True,ignore=shutil.ignore_patterns('.git'))
def edit(name,old,new):
 p=dst/name;s=p.read_text()
 if s.count(old)!=1:raise RuntimeError(f'patch anchor changed: {name}: {old}')
 p.write_text(s.replace(old,new))
edit('include/hbf_eventlab/architecture/execution_configuration.hpp',
 'struct ExecutionConfiguration {',
 '''struct ExecutionConfiguration {
    // Research overlay: 0 keeps donor ideal channel. Not OCP-mandated timings.
    std::uint64_t core_bytes_per_ns=0;
    Tick core_propagation{0};
    std::function<void(ChannelId,std::uint32_t,Tick,Tick,Tick)> core_observer;''')
edit('include/hbf_eventlab/runtime/device_driver.hpp','    EventId schedule(Tick,EventPhase,std::function<void()>);',
 '''    std::map<std::pair<ChannelId,std::uint32_t>,Tick> core_available_;
    Tick core_transfer(BankKey bank) {
        if(!config_.core_bytes_per_ns) return events_.now();
        auto& available=core_available_[{bank.channel,topology_.core_channel(bank.die)}];
        const auto start=std::max(available.value,events_.now().value);
        const auto numerator=checked_mul(dlu_bytes,1000);
        const auto duration=numerator/config_.core_bytes_per_ns+(numerator%config_.core_bytes_per_ns!=0);
        available=Tick{checked_add(start,duration)};
        if(config_.core_observer) config_.core_observer(bank.channel,topology_.core_channel(bank.die),events_.now(),Tick{start},available);
        return Tick{checked_add(available.value,config_.core_propagation.value)};
    }
    EventId schedule(Tick,EventPhase,std::function<void()>);''')
edit('src/runtime/device_driver.cpp',
 'schedule(after(events_.now(),config_.media_timing.program),EventPhase::Completion,',
 'schedule(after(core_transfer(bank),config_.media_timing.program),EventPhase::Completion,')
edit('src/runtime/device_driver.cpp',
 '''                cache_.finish_fill(fill); reads_.finish_read(op.id);''',
 '''                // Separate media completion from buffer-ready/bank-release completion.
                emit("sense-media-finish",bank.channel,ticket,op.physical);
                // Reserve bus at sense completion, not at a future guessed arrival.
                schedule(core_transfer(bank),EventPhase::Completion,[this,op,fill,bank,ticket] {
                cache_.finish_fill(fill); reads_.finish_read(op.id);''')
edit('src/runtime/device_driver.cpp',
 '''                emit("sense-finish",bank.channel,ticket,op.physical); request_pump(bank.channel);
            });''',
 '''                emit("sense-finish",bank.channel,ticket,op.physical); request_pump(bank.channel);
                });
            });''')

edit('src/configuration/simulation_configuration.cpp',
 '    add("execution.media_timing.sense_ps",e.media_timing.sense);',
 '    add("execution.core_bytes_per_ns",e.core_bytes_per_ns);add("execution.core_propagation_ps",e.core_propagation);\n    add("execution.media_timing.sense_ps",e.media_timing.sense);')
edit('src/configuration/simulation_configuration.cpp',
 'Core Channel = ideal', 'Core Channel = overlay (0 rate: ideal; positive rate: finite shared half-duplex)')

edit('include/hbf_eventlab/architecture/execution_configuration.hpp', '#include <string>', '#include <string>\n#include <functional>')

# Checked reset integration in the full donor driver/host path.
exec(compile((pathlib.Path(__file__).parent/'driver_reset_overlay.py').read_text(),
             str(pathlib.Path(__file__).parent/'driver_reset_overlay.py'),'exec'))
exec(compile((pathlib.Path(__file__).parent/'external_reset_overlay.py').read_text(),
             str(pathlib.Path(__file__).parent/'external_reset_overlay.py'),'exec'))

if len(sys.argv)>3 and sys.argv[3] != 'OFF':
 exec(compile((pathlib.Path(__file__).parent/'fcfs_index_overlay.py').read_text(),
              str(pathlib.Path(__file__).parent/'fcfs_index_overlay.py'),'exec'))
exec(compile((pathlib.Path(__file__).parent/'cache_policy_overlay.py').read_text(),
             str(pathlib.Path(__file__).parent/'cache_policy_overlay.py'),'exec'))

if len(sys.argv)<5 or sys.argv[4] != 'OFF':
 exec(compile((pathlib.Path(__file__).parent/'device_index_overlay.py').read_text(),
              str(pathlib.Path(__file__).parent/'device_index_overlay.py'),'exec'))
exec(compile((pathlib.Path(__file__).parent/'link_v3_overlay.py').read_text(),
             str(pathlib.Path(__file__).parent/'link_v3_overlay.py'),'exec'))
exec(compile((pathlib.Path(__file__).parent/'page_profile_overlay.py').read_text(),
             str(pathlib.Path(__file__).parent/'page_profile_overlay.py'),'exec'))
if len(sys.argv)>5 and sys.argv[5]!='OFF' and sys.argv[4]!='OFF':
 exec(compile((pathlib.Path(__file__).parent/'page_read_index_overlay.py').read_text(),
              str(pathlib.Path(__file__).parent/'page_read_index_overlay.py'),'exec'))

# Optional caller-owned sector payloads use the existing Device data path.
# A received token can address an immutable 64-byte chunk outside the model.
edit('include/hbf_eventlab/host/workload.hpp', '#include <string>', '#include <string>\n#include <memory>')
edit('include/hbf_eventlab/host/workload.hpp', '    std::optional<Tick> offered_at;',
 '''    std::optional<Tick> offered_at;
    std::shared_ptr<const std::vector<DataToken>> write_payload;''')
edit('src/host/global_request_splitter.cpp', '    std::vector<Fragment> out;',
 '''    if (r.write_payload && (r.op != Op::Write || r.write_payload->size() != r.bytes / host_unit_bytes))
        throw std::invalid_argument("write payload must supply one token per 64-byte sector");
    std::vector<Fragment> out;''')
edit('src/host/global_request_splitter.cpp', '        if(profile_)profile_->add(RuntimeCounter::SplitFragments);',
 '''        if (r.write_payload) out.back().data = r.write_payload->at(offset / host_unit_bytes);
        if(profile_)profile_->add(RuntimeCounter::SplitFragments);''')
edit('include/hbf_eventlab/host/host_driver.hpp',
 '    void set_completion_handler(std::function<void(const GlobalCompletion&)>);',
 '''    void set_completion_handler(std::function<void(const GlobalCompletion&)>);
    // Returns validated read sectors before their parent completion callback.
    void set_read_sector_handler(std::function<void(GlobalRequestId, GlobalByteAddress, DataToken)> handler) {
        read_sector_ = std::move(handler);
    }''')
edit('include/hbf_eventlab/host/host_driver.hpp', '    std::function<void(const GlobalCompletion&)> completion_;',
 '''    std::function<void(const GlobalCompletion&)> completion_;
    std::function<void(GlobalRequestId, GlobalByteAddress, DataToken)> read_sector_;''')
edit('src/host/host_driver.cpp', '        finish_work(u.fragments.front().id,success,rr.status==ReadStatus::Success?"DataMismatch":',
 '''        if (success && read_sector_) {
            success = rr.data.has_value();
            if (success) read_sector_(request.id, u.fragments.front().global, *rr.data);
        }
        finish_work(u.fragments.front().id,success,rr.status==ReadStatus::Success?"DataMismatch":''')

# OCP v0.7 Table 12: status 0x5 carries valid corrected data and a refresh
# reason. The device annotates the particular command that caused a NAND read.
# Cache hits do not fabricate new ECC measurements.
edit('include/hbf_eventlab/common/types.hpp',
 '    UnwrittenPage = 7, PendingWriteMissing = 0xA\n};',
 '''    CorrectedRefresh = 5, UnwrittenPage = 7, PendingWriteMissing = 0xA
};
enum class CorrectedReadReason : std::uint8_t { None = 0, ExcessReads = 1, BlockHealth = 2 };
inline bool read_has_valid_data(ReadStatus s) {
    return s == ReadStatus::Success || s == ReadStatus::CorrectedRefresh;
}''')
edit('include/hbf_eventlab/common/host_protocol.hpp',
 '    ReadRestrictionReason restriction = ReadRestrictionReason::None;',
 '''    ReadRestrictionReason restriction = ReadRestrictionReason::None;
    CorrectedReadReason corrected_reason = CorrectedReadReason::None;''')
edit('include/hbf_eventlab/runtime/read_path.hpp', 'void finish_read(ReadOperationId);',
     'void finish_read(ReadOperationId, CorrectedReadReason = CorrectedReadReason::None);')
edit('include/hbf_eventlab/runtime/read_path.hpp', 'ReadRestrictionReason::None; };',
     'ReadRestrictionReason::None; CorrectedReadReason corrected = CorrectedReadReason::None; };')
edit('src/runtime/read_path.cpp', '(result.status==ReadStatus::Success)!=data.has_value()',
     'read_has_valid_data(result.status)!=data.has_value()')
edit('src/runtime/read_path.cpp', 'void ReadPath::finish_read(ReadOperationId id) {',
     'void ReadPath::finish_read(ReadOperationId id, CorrectedReadReason corrected) {')
edit('src/runtime/read_path.cpp', '    complete(p,it->second.result,std::move(it->second.data));',
 '''    auto result = it->second.result;
    if (result.status == ReadStatus::Success && corrected != CorrectedReadReason::None) {
        result.status = ReadStatus::CorrectedRefresh;
        result.corrected = corrected;
    }
    complete(p,result,std::move(it->second.data));''')
edit('src/runtime/read_path.cpp', 'p.response->restriction};',
     'p.response->restriction,p.response->corrected};')
edit('src/runtime/read_path.cpp', 'p.response->restriction});',
     'p.response->restriction,p.response->corrected});')
edit('include/hbf_eventlab/runtime/device_driver.hpp',
     '    void set_program_outcome(',
 '''    void set_corrected_read(std::function<CorrectedReadReason(const ReadOperation&)> f) {
        corrected_read_ = std::move(f);
    }
    void set_program_outcome(''')
edit('include/hbf_eventlab/runtime/device_driver.hpp',
     '    std::map<std::pair<ChannelId,std::uint32_t>,Tick> core_available_;',
 '''    std::function<CorrectedReadReason(const ReadOperation&)> corrected_read_;
    std::map<std::pair<ChannelId,std::uint32_t>,Tick> core_available_;''')
edit('src/runtime/device_driver.cpp', 'cache_.finish_fill(fill); reads_.finish_read(op.id);',
 '''cache_.finish_fill(fill);
                reads_.finish_read(op.id, corrected_read_ ? corrected_read_(op) : CorrectedReadReason::None);''')
edit('include/hbf_eventlab/host/host_driver.hpp', '    void set_read_sector_handler(',
 '''    void set_corrected_read_handler(std::function<void(GlobalRequestId, const ReadResponse&)> f) {
        corrected_read_ = std::move(f);
    }
    void set_read_sector_handler(''')
edit('include/hbf_eventlab/host/host_driver.hpp', '    std::function<void(GlobalRequestId, GlobalByteAddress, DataToken)> read_sector_;',
 '''    std::function<void(GlobalRequestId, GlobalByteAddress, DataToken)> read_sector_;
    std::function<void(GlobalRequestId, const ReadResponse&)> corrected_read_;''')
edit('src/host/host_driver.cpp', 'success=rr.status==ReadStatus::Success;',
     'success=read_has_valid_data(rr.status) && rr.data.has_value();')
edit('src/host/host_driver.cpp', '        finish_work(u.fragments.front().id,success,rr.status==ReadStatus::Success?"DataMismatch":',
 '''        if (success && rr.status==ReadStatus::CorrectedRefresh && corrected_read_)
            corrected_read_(request.id,rr);
        finish_work(u.fragments.front().id,success,read_has_valid_data(rr.status)?"DataMismatch":''')

# A retired physical block is replaced by a previously unused same-bank spare.
# Cache entries are physically tagged. Other blocks remain valid across repair.
edit('include/hbf_eventlab/host/host_driver.hpp', '    void set_corrected_read_handler(',
 '''    void set_capacity_retirement_handler(std::function<void(LogicalBlockKey, const WriteResponse&)> f) {
        capacity_retirement_ = std::move(f);
    }
    void set_corrected_read_handler(''')
edit('include/hbf_eventlab/host/host_driver.hpp', '    std::function<void(GlobalRequestId, const ReadResponse&)> corrected_read_;',
 '''    std::function<void(LogicalBlockKey, const WriteResponse&)> capacity_retirement_;
    std::function<void(GlobalRequestId, const ReadResponse&)> corrected_read_;''')
edit('src/host/host_driver.cpp', '        success=wr.status==WriteStatus::Success;',
 '''        if (wr.status == WriteStatus::CapacityUnusable && capacity_retirement_)
            capacity_retirement_(block, wr);
        success=wr.status==WriteStatus::Success;''')
edit('include/hbf_eventlab/runtime/write_path.hpp',
 '    void set_cache_invalidator(std::function<void()> f) { invalidate_cache_=std::move(f); }',
 '''    void set_cache_invalidator(std::function<void()> f) {
        invalidate_cache_ = [all=std::move(f)](PhysicalBlockKey) { all(); };
    }
    void set_block_cache_invalidator(std::function<void(PhysicalBlockKey)> f) { invalidate_cache_=std::move(f); }''')
edit('include/hbf_eventlab/runtime/write_path.hpp',
 'std::function<void()> invalidate_cache_ = [] {};',
 'std::function<void(PhysicalBlockKey)> invalidate_cache_ = [](PhysicalBlockKey) {};')
edit('src/runtime/write_path.cpp',
 'capacity_.repair_block(logical.block, invalidate_cache_)',
 'capacity_.repair_block(logical.block, [&] { invalidate_cache_(block_of(physical)); })')
edit('src/runtime/device_driver.cpp',
 'writes_.set_cache_invalidator([this]{ cache_.invalidate_all(); });',
 'writes_.set_block_cache_invalidator([this](PhysicalBlockKey failed){ cache_.invalidate(failed); });')

# Backpressure ordinary Host-to-Device handoffs at the local command boundary.
# A handed command keeps its existing acceptance/response callbacks. Eligible
# fragments and recovery replays resume through the unchanged Host send policy.
edit('include/hbf_eventlab/host/host_driver.hpp',
 '    void set_runtime_profile(RuntimeProfile&);',
 '''    void set_runtime_profile(RuntimeProfile&);
    void pause_handoffs(bool paused);
    std::optional<Tick> oldest_held_handoff() const;''')
edit('include/hbf_eventlab/host/host_driver.hpp',
 '        std::optional<EventId> pump;',
 '''        std::optional<EventId> pump;
        std::optional<Tick> handoff_held_since;''')
edit('include/hbf_eventlab/host/host_driver.hpp',
 '    std::vector<Channel> channels_;',
 '''    std::vector<Channel> channels_;
    bool handoffs_paused_ = false;''')
edit('include/hbf_eventlab/host/host_driver.hpp',
 '    LogicalBlockKey block; std::uint64_t pass;',
 '''    LogicalBlockKey block; std::uint64_t pass;
    bool replay = false; std::uint32_t bytes = 0; Op op = Op::Read;''')
edit('src/host/host_driver.cpp',
 'u.fragments.front().logical.block,u.pass});',
 'u.fragments.front().logical.block,u.pass,u.replay,static_cast<std::uint32_t>(u.fragments.size()*host_unit_bytes),u.op});')
edit('src/host/host_driver.cpp', 'void HostDriver::pump(ChannelId ch) {',
 '''void HostDriver::pause_handoffs(bool paused) {
    if (handoffs_paused_ == paused) return;
    handoffs_paused_ = paused;
    for (ChannelId ch=0; ch<channels_.size(); ++ch) {
        auto& channel=channels_[ch];
        if (!paused) channel.handoff_held_since.reset();
        // Re-evaluate port-blocked eligible commands on a trip and wake held
        // commands on cooling, even if no Device credit notification follows.
        if (!channel.queue.empty()) request_pump(ch);
    }
}
std::optional<Tick> HostDriver::oldest_held_handoff() const {
    std::optional<Tick> first;
    if (handoffs_paused_) for (const auto& channel:channels_)
        if (channel.handoff_held_since && (!first || *channel.handoff_held_since < *first))
            first=channel.handoff_held_since;
    return first;
}
void HostDriver::pump(ChannelId ch) {''')
edit('src/host/host_driver.cpp', '    if(channel.wait) {port_.notifications().cancel(*channel.wait);channel.wait.reset();}',
 '''    const auto prior_hold=channel.handoff_held_since;
    channel.handoff_held_since.reset();
    if(channel.wait) {port_.notifications().cancel(*channel.wait);channel.wait.reset();}''')
edit('src/host/host_driver.cpp',
 '        if(!u.command)u.command=CommandId{checked_add(next_command_,1)},next_command_=u.command->value;',
 '''        if (handoffs_paused_) {
            channel.handoff_held_since=prior_hold.value_or(events_.now());
            if (!prior_hold) emit("held",u);
            break;
        }
        if(!u.command)u.command=CommandId{checked_add(next_command_,1)},next_command_=u.command->value;''')

# OCP v0.7 Tables 8/12: a 0x4 ends the affected read without data; 0x6
# requests a new AR for the same sector using the stage returned in RUSER.
edit('include/hbf_eventlab/common/types.hpp', '    CorrectedRefresh = 5, UnwrittenPage = 7,',
     '    UncorrectableRefresh = 4, CorrectedRefresh = 5, RetryRequired = 6, UnwrittenPage = 7,')
edit('include/hbf_eventlab/common/host_protocol.hpp', '    std::optional<ReadGroup> read_group;',
     '''    std::optional<ReadGroup> read_group;
    std::uint8_t retry_stage = 0; // ARUSER[8:6]; this product profile uses 0 for regular reads.''')
edit('include/hbf_eventlab/common/host_protocol.hpp', '    CorrectedReadReason corrected_reason = CorrectedReadReason::None;',
     '''    CorrectedReadReason corrected_reason = CorrectedReadReason::None;
    std::uint8_t user_info = 0; // RUSER[8:6], interpreted according to status.''')
edit('include/hbf_eventlab/common/host_protocol.hpp', 'struct WriteResponse {',
     '''struct ReadFault {
    ReadStatus status = ReadStatus::Success;
    std::uint8_t user_info = 0;
};
struct WriteResponse {''')
edit('src/runtime/command_admission.cpp', '    if ((cmd.read_hint != ReadHint::Regular',
     '''    if (cmd.retry_stage > 7 || (cmd.retry_stage && cmd.op != Op::Read))
        return {CommandError::InvalidUserField,{}};
    if ((cmd.read_hint != ReadHint::Regular''')
edit('include/hbf_eventlab/runtime/read_path.hpp', '    ReadHint hint;',
     '    ReadHint hint;\n    std::uint8_t retry_stage = 0;')
edit('src/runtime/read_path.cpp', 'p.command.axi_id,p.command.read_hint};',
     'p.command.axi_id,p.command.read_hint,p.command.retry_stage};')
edit('include/hbf_eventlab/runtime/read_path.hpp', 'void finish_read(ReadOperationId, CorrectedReadReason = CorrectedReadReason::None);',
     'void finish_read(ReadOperationId, CorrectedReadReason = CorrectedReadReason::None, ReadFault = {});')
edit('include/hbf_eventlab/runtime/read_path.hpp', 'CorrectedReadReason corrected = CorrectedReadReason::None; };',
     'CorrectedReadReason corrected = CorrectedReadReason::None; std::uint8_t user_info = 0; };')
edit('src/runtime/read_path.cpp','void ReadPath::finish_read(ReadOperationId id, CorrectedReadReason corrected) {',
     'void ReadPath::finish_read(ReadOperationId id, CorrectedReadReason corrected, ReadFault fault) {')
edit('src/runtime/read_path.cpp', '''    if (result.status == ReadStatus::Success && corrected != CorrectedReadReason::None) {
        result.status = ReadStatus::CorrectedRefresh;
        result.corrected = corrected;
    }''',
     '''    if (result.status == ReadStatus::Success && fault.status != ReadStatus::Success) {
        result.status = fault.status;
        result.user_info = fault.user_info;
        release_result(it->second.data, p.command.address.channel);
    } else if (result.status == ReadStatus::Success && corrected != CorrectedReadReason::None) {
        result.status = ReadStatus::CorrectedRefresh;
        result.corrected = corrected;
        result.user_info = static_cast<std::uint8_t>(corrected);
    }''')
for ending in ('};','});'):
 edit('src/runtime/read_path.cpp','p.response->restriction,p.response->corrected'+ending,
      'p.response->restriction,p.response->corrected,p.response->user_info'+ending)

edit('include/hbf_eventlab/runtime/device_driver.hpp', '    void set_corrected_read(',
     '''    void set_read_fault(std::function<ReadFault(const ReadOperation&)> f) { read_fault_ = std::move(f); }
    void set_corrected_read(''')
edit('include/hbf_eventlab/runtime/device_driver.hpp', '    std::function<CorrectedReadReason(const ReadOperation&)> corrected_read_;',
     '''    std::function<ReadFault(const ReadOperation&)> read_fault_;
    std::function<CorrectedReadReason(const ReadOperation&)> corrected_read_;''')
edit('src/runtime/device_driver.cpp', '    auto result=cache_.pin(*probe.target);',
     '''    // A host-directed retry recalibrates at NAND, even if a sibling filled this DLU.
    if (t.input.command.retry_stage) return false;
    auto result=cache_.pin(*probe.target);''')
edit('src/runtime/device_driver.cpp', 'if(cache_.contains(*p.target))',
     'if(!t.input.command.retry_stage && cache_.contains(*p.target))')
edit('src/runtime/device_driver.cpp', '            ++stats_.senses; emit("sense-issue",ch,ticket,operation->physical);',
     '''            if (operation->retry_stage) emit("retry-sense",ch,ticket,operation->physical);
            ++stats_.senses; emit("sense-issue",ch,ticket,operation->physical);''')
edit('src/runtime/device_driver.cpp', '''                cache_.finish_fill(fill);
                reads_.finish_read(op.id, corrected_read_ ? corrected_read_(op) : CorrectedReadReason::None);''',
     '''                const auto fault = read_fault_ ? read_fault_(op) : ReadFault{};
                const bool valid = fault.status == ReadStatus::Success;
                if ((valid && fault.user_info != 0) ||
                    (fault.status == ReadStatus::UncorrectableRefresh && (fault.user_info < 1 || fault.user_info > 2)) ||
                    (fault.status == ReadStatus::RetryRequired && (fault.user_info < 1 || fault.user_info > 7)) ||
                    (!valid && fault.status != ReadStatus::UncorrectableRefresh && fault.status != ReadStatus::RetryRequired))
                    throw std::logic_error("invalid read fault status or RUSER");
                if (valid) cache_.finish_fill(fill);
                else cache_.cancel_fill(fill);
                const auto corrected = valid && corrected_read_ ? corrected_read_(op) : CorrectedReadReason::None;
                reads_.finish_read(op.id,corrected,fault);''')

edit('include/hbf_eventlab/host/host_driver.hpp', '    void set_corrected_read_handler(',
     '''    void set_read_retry_budget(std::uint32_t budget) { read_retry_budget_ = budget; }
    void set_read_error_handler(std::function<void(GlobalRequestId, GlobalByteAddress, const ReadResponse&,
                                                   std::uint8_t, bool)> handler) { read_error_ = std::move(handler); }
    void set_corrected_read_handler(''')
edit('include/hbf_eventlab/host/host_driver.hpp', '        std::uint64_t handoffs=0;',
     '''        std::uint8_t read_retry_stage=0;
        std::uint32_t read_retries=0;
        std::uint64_t handoffs=0;''')
edit('include/hbf_eventlab/host/host_driver.hpp','    std::function<void(GlobalRequestId, const ReadResponse&)> corrected_read_;',
     '''    std::uint32_t read_retry_budget_=0;
    std::function<void(GlobalRequestId, GlobalByteAddress, const ReadResponse&, std::uint8_t, bool)> read_error_;
    std::function<void(GlobalRequestId, const ReadResponse&)> corrected_read_;''')
edit('include/hbf_eventlab/host/host_driver.hpp','std::uint32_t bytes = 0; Op op = Op::Read;',
     'std::uint32_t bytes = 0; Op op = Op::Read; std::uint8_t retry_stage = 0;')
edit('src/host/host_driver.cpp','static_cast<std::uint32_t>(u.fragments.size()*host_unit_bytes),u.op});',
     'static_cast<std::uint32_t>(u.fragments.size()*host_unit_bytes),u.op,u.read_retry_stage});')
edit('src/host/host_driver.cpp','0,u.hint,u.group},{}', '0,u.hint,u.group,u.read_retry_stage},{}')
edit('src/host/host_driver.cpp','    bool success=false;', '    bool success=false;\n    bool retry_read=false;')
edit('src/host/host_driver.cpp', '''        finish_work(u.fragments.front().id,success,read_has_valid_data(rr.status)?"DataMismatch":
                    "ReadStatus:"+std::to_string(static_cast<unsigned>(rr.status)));''',
     '''        if (rr.status == ReadStatus::UncorrectableRefresh || rr.status == ReadStatus::RetryRequired) {
            if (rr.data) throw std::logic_error("UECC response has valid data");
            retry_read = rr.status == ReadStatus::RetryRequired && u.read_retries < read_retry_budget_;
            if (read_error_)
                read_error_(request.id,u.fragments.front().global,rr,u.read_retry_stage,retry_read);
            if (retry_read) {
                ++u.read_retries;
            }
        }
        if (!retry_read) {
            const auto reason = read_has_valid_data(rr.status) ? "DataMismatch" :
                rr.status == ReadStatus::RetryRequired ? "ReadRetryBudgetExhausted" :
                "ReadStatus:"+std::to_string(static_cast<unsigned>(rr.status));
            finish_work(u.fragments.front().id,success,reason);
        }''')
edit('src/host/host_driver.cpp','    emit("response",u,id);advance();',
     '''    emit("response",u,id);
    if (retry_read) {
        u.read_retry_stage = std::get<ReadResponse>(response.response).user_info;
        requeue(u); // reuse the logical sector, allocate a new wire command on handoff
        update_read_indices(u);
    }
    advance();''')

# Explicit read-only burst profile used by the detailed replay.
exec(compile((pathlib.Path(__file__).parent/'detailed_read_overlay.py').read_text(),
             str(pathlib.Path(__file__).parent/'detailed_read_overlay.py'),'exec'))

exec(compile((pathlib.Path(__file__).parent/'sg3_read_overlay.py').read_text(),
             str(pathlib.Path(__file__).parent/'sg3_read_overlay.py'),'exec'))
