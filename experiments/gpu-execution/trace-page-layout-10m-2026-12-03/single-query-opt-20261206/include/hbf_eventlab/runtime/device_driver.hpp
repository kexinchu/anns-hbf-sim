#pragma once
#include "hbf_eventlab/interfaces/host_port.hpp"
#include "hbf_eventlab/interfaces/statistics_sink.hpp"
#include "hbf_eventlab/runtime/read_path.hpp"
#include "hbf_eventlab/runtime/bank_cache.hpp"
#include "hbf_eventlab/runtime/link_buffers.hpp"
#include "hbf_eventlab/policies/reference_address_layout.hpp"
#include "hbf_eventlab/policies/read_dispatch.hpp"
#include "hbf_eventlab/policies/execution_policies.hpp"
#include <variant>
#include <array>
#include <array>
#include <memory>

namespace hbf_eventlab {
struct DeviceActivity {
    std::size_t unsettled_transfers=0, ingress=0, in_flight_requests=0, outstanding=0,
                pending_dlus=0, bank_operations=0, waiting_erases=0, window_reads=0,
                queued_reads=0, egress=0, in_flight_responses=0, feedback_events=0,
                protected_cache_slots=0, filling_cache_slots=0, scheduled_driver_events=0, queued_wakeups=0;
    bool drained() const;
};
struct DeviceStatistics {
    std::uint64_t handoffs=0, request_transfers=0, accepted=0, delivered=0,
                  senses=0, cache_hits=0, programs=0, erases=0, window_batches=0,
                  cache_blocked=0, ingress_attempts=0;
};
struct DeviceTrace {
    const char* action;
    Tick at;
    ChannelId channel;
    std::uint64_t identity;
    std::optional<PhysicalNandAddress> target;
};
// Autonomous local-device execution. HostDriver supplies Global splitting/recovery.
// All mutation lives on the EventQueue thread. Events and supplied policies outlive driver.
class DeviceDriver : public IHostPort {
public:
    using Receiver=std::function<void(const DeliveredResponse&)>;
    DeviceDriver(StaticDeviceDescription,ExecutionConfiguration,EventQueue&,
                 std::unique_ptr<INandSchedulingPolicy> = {},
                 std::unique_ptr<IUcieArbitrationPolicy> = {},
                 std::unique_ptr<IReadDispatchPolicy> = {});
    ~DeviceDriver();
    DeviceDriver(const DeviceDriver&)=delete;
    DeviceDriver& operator=(const DeviceDriver&)=delete;
    std::vector<WaitObservation> channel_send_blockers(ChannelId) const override;
    // Taken starts serialization and reserves RX; no synchronous callback.
    // NotTaken retains source ownership: subscribe returned keys before retrying.
    HandoffResult try_submit(const LocalTransaction&,Receiver,AcceptanceObserver = {}) override;
    AdmissionWaitRegistry& notifications() { return signals_; }
    // Read-only adapter calls only before any host transfer; no writes/reset/remap.
    void import_initial_page(ChannelAddress a,const PageData& data) {
        if(next_attempt_)throw std::logic_error("image import after input");
        media_.import_initial_page(capacity_.inspect(a),data);
    }
    void set_runtime_profile(RuntimeProfile& profile) {
        if(next_attempt_)throw std::logic_error("attach Device diagnostics before input");
        signals_.set_runtime_profile(profile);
    }
    const StaticDeviceDescription& description() const { return description_; }
    const ExecutionConfiguration& configuration() const { return config_; }
    const CoreChannelTopology& topology() const { return topology_; }
    const ReferenceAddressLayout& layout() const { return layout_; }
    const NandMediaState& media() const { return media_; }
    const WritePath& writes() const { return writes_; }
    const ReadPath& reads() const { return reads_; }
    const BankCache& cache() const { return cache_; }
    const BufferBudget& ingress(ChannelId ch) const;
    const BufferBudget& egress(ChannelId ch) const { return egress_.budget(ch); }
    const DeviceRuntimeState& resources() const { return runtime_; }
    // Read-only diagnostic for verifying configured retirement budget.
    std::uint64_t capacity_hole_limit(ChannelId ch) const { return capacity_.hole_limit(ch); }
    DeviceActivity activity() const;
    const DeviceStatistics& statistics() const { return stats_; }
    // Attach before the first transfer. No sink means no measurement history.
    void set_statistics_sink(IStatisticsSink&);
    // Fault input and optional streaming diagnostics; no unbounded history in Device.
    void set_program_outcome(std::function<ProgramOutcome(const ProgramOperation&)> f) { outcome_=std::move(f); }
    void set_trace(std::function<void(const DeviceTrace&)> f) { trace_=std::move(f); }
    struct ExternalPacket { std::uint64_t epoch; DeliveredResponse delivery; };
    void hold_external_responses(bool hold) { external_hold_=hold; }
    std::vector<ExternalPacket> take_external_packets();
    bool receive_external(const ExternalPacket&);
    std::optional<HandoffResult> try_submit_external(std::uint64_t,std::uint64_t,const LocalTransaction&,Receiver,AcceptanceObserver = {});
    std::size_t external_pending() const { return external_waiters_.size(); }
    std::array<std::uint64_t,4> reset_domains(ChannelId ch) const;
    PhysicalNandAddress physical_address(ChannelAddress a) const { return capacity_.inspect(a); }
    std::uint32_t reset_csr_read(ChannelId,unsigned) const;
    void reset_csr_write(ChannelId,unsigned,std::uint32_t);
    void reset_fault(ChannelId,bool power_loss=false,int die=-1,unsigned type=2);
    bool reset_recover(ChannelId);
    bool uncertain(ChannelAddress a) const { return reset_unknown_.count(block_of(capacity_.inspect(a))); }
    void declare_discardable(ChannelId,std::uint64_t);
    bool quiesce_pair(ChannelId,std::uint64_t,std::uint64_t);
    void cancel_quiesce(ChannelId,std::uint64_t,std::uint64_t);
    RemapResult commit_swap(ChannelId,std::uint64_t,std::uint64_t);
private:
    struct ResetControl {bool power=true,ready=true,enabled=true;unsigned type=0;Tick boot{};int fault_die=-1;std::uint64_t link_epoch=0,aou_epoch=0,warm_epoch=0;};
    struct ExternalWaiter { std::uint64_t epoch; ChannelId channel; CommandId command; unsigned die; DeliveredResponse delivery; Receiver receiver; };
    std::map<std::uint64_t,ExternalWaiter> external_waiters_;
    std::map<CommandKey,std::pair<std::uint64_t,std::uint64_t>> request_watermarks_;
    std::vector<ExternalPacket> external_packets_;
    bool external_hold_=false;
    static constexpr std::size_t external_limit_=256;
    void detach_external(DeliveredResponse,Receiver,ChannelAddress,std::uint64_t);
    void reset_external(ChannelId,int,unsigned);
    void flush_external();
    std::map<ChannelId,ResetControl> reset_controls_;
    std::set<PhysicalBlockKey> reset_unknown_;
    bool reset_blocked(ChannelId ch) const;
    bool reset_block_fenced(PhysicalBlockKey) const;
    enum class Stage { Link, Ingress, Accepted, Egress, ResponseLink, Feedback };
    struct Transaction {
        TransferAttemptId id;
        LocalTransaction input;
        Receiver receiver;
        AcceptanceObserver acceptance;
        Stage stage=Stage::Link;
        std::uint64_t accepted_sequence=0;
        std::optional<WaitId> wait;
        std::optional<ReadCandidate> read;
        bool released=false,cache_pending=false,reset_invalidated=false;
        bool response_known=false;
        std::uint64_t link_epoch=0;
        std::optional<ReadResultLease> cache_result;
        std::optional<PhysicalNandAddress> target;
        std::optional<ReadResultId> egress;
        bool egress_in_path=false;
        std::optional<DeviceResponse> delivered;
    };
    struct Channel {
        Channel(BufferCapacity c,const IReadDispatchPolicy& policy):rx(c),window(policy) {}
        BufferBudget rx;
        ReadDispatchWindow window;
        std::optional<EventId> pump,timer;
        std::optional<WaitId> response_wait;
        bool request_busy=false,response_busy=false;
        std::size_t request_flights=0,response_flights=0,feedback=0;
        std::array<std::map<std::uint64_t,Transaction*>,6> stages;
        std::array<std::map<std::uint64_t,Transaction*>,3> page_reads;
        std::map<std::uint64_t,Transaction*> response_reads,response_writes;
        std::set<std::uint64_t> transactions; // active directory for this channel, never payload copies
        std::map<DluKey,std::uint64_t> programs;
        std::map<CandidateId,std::uint64_t> erases;
    };
    std::map<std::pair<ChannelId,std::uint32_t>,Tick> core_available_;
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
    EventId schedule(Tick,EventPhase,std::function<void()>);
    void refresh_page_read(Transaction& t) {
        auto& dirs=channels_[t.input.command.address.channel]->page_reads;
        const bool pending=t.stage==Stage::Accepted && t.read && !t.cache_pending;
        const bool ready=pending && t.released && !t.wait;
        const bool cache_probe=pending && (!t.wait || t.response_known);
        for(unsigned i=0;i<3;++i) {
            if(i==2?cache_probe:(i?ready:pending)) dirs[i].insert_or_assign(t.id.value,&t);
            else dirs[i].erase(t.id.value);
        }
    }
    const std::map<std::uint64_t,Transaction*>& page_reads(ChannelId,unsigned) const;
    void set_stage(Transaction& t,Stage next) {
        auto& c=*channels_[t.input.command.address.channel];
        auto& old=c.stages[static_cast<unsigned>(t.stage)];
        if(old.erase(t.id.value)!=1)throw std::logic_error("missing device stage entry");
        t.stage=next;
        if(next!=Stage::Accepted)c.response_reads.erase(t.id.value);
        if(next==Stage::Accepted && t.input.command.op==Op::Write)c.response_writes.insert_or_assign(t.id.value,&t);
        else c.response_writes.erase(t.id.value);
        if(!c.stages[static_cast<unsigned>(next)].emplace(t.id.value,&t).second)
            throw std::logic_error("duplicate device stage entry");
        refresh_page_read(t);
    }
    const std::map<std::uint64_t,Transaction*>& stage_transactions(ChannelId,Stage) const;
    void pump(ChannelId);
    void request_pump(ChannelId);
    void watch_responses(ChannelId);
    void wait(Transaction&,const std::vector<WaitKey>&);
    bool admit(Transaction&);
    void release_batches(ChannelId,const std::vector<DispatchBatch>&);
    void update_timer(ChannelId);
    void remove_window(Transaction&);
    bool try_cache(Transaction&);
    void execute_media(ChannelId);
    void queue_responses(ChannelId);
    void start_response(ChannelId);
    void deliver(std::uint64_t);
    void notify_cache(BankKey);
    void notify_bank(BankKey);
    bool prior_sense(const Transaction&,BankKey,std::map<std::uint64_t,ReadProbe>&) const;
    void notify_sense_order(const Transaction&);
    void emit(const char*,ChannelId,std::uint64_t,std::optional<PhysicalNandAddress> = {});
    Transaction* find(ChannelId,CommandId);
    static WaitKey bank_wait(WaitReason,BankKey);
    StaticDeviceDescription description_;
    ExecutionConfiguration config_;
    EventQueue& events_;
    CoreChannelTopology topology_;
    ReferenceAddressLayout layout_;
    ZoneMapping zones_;
    BlockReplacement replacements_;
    NandMediaState media_;
    CapacityRetirementCoordinator capacity_;
    AdmissionWaitRegistry signals_;
    CommandAdmission admission_;
    BankCache cache_;
    EgressBuffer egress_;
    WritePath writes_;
    ReadPath reads_;
    DeviceRuntimeState runtime_;
    std::unique_ptr<INandSchedulingPolicy> nand_policy_;
    std::unique_ptr<IUcieArbitrationPolicy> link_policy_;
    std::unique_ptr<IReadDispatchPolicy> dispatch_policy_;
    std::vector<std::unique_ptr<Channel>> channels_;
    std::map<std::uint64_t,Transaction> transactions_;
    std::map<CommandKey,std::uint64_t> identities_;
    std::set<EventId> events_owned_;
    std::uint64_t next_attempt_=0;
    DeviceStatistics stats_;
    IStatisticsSink* statistics_sink_=nullptr;
    std::function<ProgramOutcome(const ProgramOperation&)> outcome_=[](const auto&){return ProgramOutcome::Success;};
    std::function<void(const DeviceTrace&)> trace_;
};
} // namespace hbf_eventlab


