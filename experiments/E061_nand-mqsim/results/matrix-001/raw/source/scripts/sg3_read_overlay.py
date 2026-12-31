"""Opt-in product assumptions for the detailed EventLab read path.

The geometry still stores one NAND and cache lane per plane. A narrower
arbitration key can serialize several planes without changing storage or tags.
"""
cfg = 'include/hbf_eventlab/architecture/execution_configuration.hpp'
driver = 'include/hbf_eventlab/runtime/device_driver.hpp'
source = 'src/runtime/device_driver.cpp'
edit(cfg, '    LinkAccounting accounting=LinkAccounting::ServiceV2;',
     '''    LinkAccounting accounting=LinkAccounting::ServiceV2;
    // SG3 Table 2 alternative. Zero keeps the section 5.1.2 rate.
    std::uint32_t sg3_payload_rate=0;''')
edit(cfg, 'return ucie_speed_profile(speed_grade).effective_gbytes_per_second;',
     'return sg3_payload_rate?sg3_payload_rate:ucie_speed_profile(speed_grade).effective_gbytes_per_second;')
edit(cfg, '    bool enable_read_burst=false;',
     '''    bool enable_read_burst=false;
    std::uint32_t arbitration_banks_per_die=0;
    Tick read_decode{0}; // pipelined processing after data ready, before egress''')
edit('src/architecture/execution_configuration.cpp',
     '    const auto& speed=ucie_speed_profile(ucie.speed_grade);',
     '''    const auto& speed=ucie_speed_profile(ucie.speed_grade);
    if(ucie.sg3_payload_rate && (ucie.speed_grade!=UcieSpeedGrade::Grade3 ||
        ucie.accounting!=LinkAccounting::PayloadV3 ||
        (ucie.sg3_payload_rate!=188 && ucie.sg3_payload_rate!=192)))
        throw std::invalid_argument("invalid SG3 payload budget");
    if(arbitration_banks_per_die && d.geometry().banks_per_die%arbitration_banks_per_die)
        throw std::invalid_argument("bank grouping must tile all plane lanes");''')
edit(driver,'    struct Transaction {','''    BankKey arbitration_key(BankKey b) const {
        if(config_.arbitration_banks_per_die) b.bank%=config_.arbitration_banks_per_die;
        return b;
    }
    struct Transaction {
'''.rstrip())
edit(driver,'        bool released=false,cache_pending=false,reset_invalidated=false;',
     '''        bool released=false,cache_pending=false,reset_invalidated=false;
        bool decode_pending=false,decode_done=false;''')
# Read ordering, acquire/release and wake-up must all use the *same* shared
# resource identity. The media address, group-independent cache and TSV
# routing retain the original physical lane. Pinned scan and indexed paths
# contain different numbers of prior-order predicate sites.
p=dst/source
s=p.read_text()
def change(old,new,n=1):
    global s
    if s.count(old) not in (n if isinstance(n,tuple) else (n,)):
        raise RuntimeError('unexpected SG3 overlay site '+old)
    s=s.replace(old,new)
change('runtime_.available(bank_of(e.physical))','runtime_.available(arbitration_key(bank_of(e.physical)))')
change('runtime_.available(bank_of(*a))','runtime_.available(arbitration_key(bank_of(*a)))')
change('runtime_.available(bank)','runtime_.available(arbitration_key(bank))')
change('runtime_.acquire(bank,','runtime_.acquire(arbitration_key(bank),')
change('runtime_.release(bank,ticket)','runtime_.release(arbitration_key(bank),ticket)',7)
change('bank_wait(WaitReason::Bank,b)','bank_wait(WaitReason::Bank,arbitration_key(b))')
change('bank_wait(WaitReason::Bank,bank)','bank_wait(WaitReason::Bank,arbitration_key(bank))')
change('bank_wait(WaitReason::SenseOrder,bank_of(*t.target))',
       'bank_wait(WaitReason::SenseOrder,arbitration_key(bank_of(*t.target)))')
change('bank_wait(WaitReason::SenseOrder,bank)','bank_wait(WaitReason::SenseOrder,arbitration_key(bank))')
change('if(!(b<bank) && !(bank<b)) return true;',
       'if(!(arbitration_key(b)<arbitration_key(bank)) && !(arbitration_key(bank)<arbitration_key(b))) return true;',(1,2))
p.write_text(s)
# Wait for ECC separately from bank/TSV occupancy. This is a pipeline delay,
# not a bandwidth guarantee. Cache references remain pinned until egress copy.
edit(source,'                auto slot=reads_.result_in(ch,cmd.id,egress_);',
     '''                if(config_.read_decode.value && !t.decode_done) {
                    if(!t.decode_pending) {
                        t.decode_pending=true;
                        emit("decode-start",ch,t.id.value);
                        schedule(after(events_.now(),config_.read_decode),EventPhase::Completion,[this,ch,id=t.id.value] {
                            auto& ready=transactions_.at(id);
                            ready.decode_pending=false; ready.decode_done=true;
                            emit("decode-ready",ch,id); request_pump(ch);
                        });
                    }
                    continue;
                }
                auto slot=reads_.result_in(ch,cmd.id,egress_);''')
edit('include/hbf_eventlab/host/workload.hpp','    bool read_burst=false, bound_read_ids=false;',
     '''    bool read_burst=false, bound_read_ids=false;
    std::size_t port_read_limit=0; // per-channel single AXI port, independent of MOCS''')
edit('src/host/host_driver.cpp',
     '            if(channel.busy_read_ids.size()>=port_.description().configuration().mocs_selected)',
     '''            if((config_.port_read_limit && channel.busy_read_ids.size()>=config_.port_read_limit) ||
               channel.busy_read_ids.size()>=port_.description().configuration().mocs_selected)''')

# Optional immutable 4 KiB page image for archived read-only traces. Samples
# are materialized at ordinary NAND issue. Both consumers synchronously copy
# the sample while the caller's scratch storage lives. No cache tag or read
# lease exists until the usual admission/order checks and resource acquisition.
edit(cfg,'    Tick read_decode{0};',
     '''    bool static_read_image=false;
    Tick read_decode{0};''')
media_h='include/hbf_eventlab/runtime/nand_media_state.hpp'
media_cpp='src/runtime/nand_media_state.cpp'
edit(media_h, 'explicit NandMediaState(Geometry g) : geometry_(g)',
     'explicit NandMediaState(Geometry g,bool image=false) : geometry_(g),image_(image)')
edit(media_h, '    Geometry geometry_;', '''    Geometry geometry_;
    bool image_;''')
edit(media_h, '    const PageData* read(PhysicalNandAddress) const;',
     '''    const PageData* read(PhysicalNandAddress) const;
    const PageData* sample(PhysicalNandAddress,PageData&) const;''')
edit(media_cpp,'void NandMediaState::erase(PhysicalBlockKey k) {',
     '''const PageData* NandMediaState::sample(PhysicalNandAddress a,PageData& scratch) const {
    const auto* page=read(a); // retains media bounds and unusable-block checks
    if(!image_) return page;
    if(a.block>=geometry_.blocks_per_bank || !blocks_.empty())
        throw std::logic_error("static read image requires immutable identity mapping");
    auto dlu=a.block*geometry_.pages_per_block+a.page;
    dlu=dlu*geometry_.dies_per_channel+a.die;
    dlu=dlu*geometry_.banks_per_die+a.bank;
    const auto global=dlu*geometry_.host_channels+a.channel;
    for(std::size_t i=0;i<scratch.size();++i)
        scratch[i]=DataToken{global*fragments_per_dlu+i+1};
    return &scratch;
}
void NandMediaState::erase(PhysicalBlockKey k) {
    if(image_) throw std::logic_error("static read image cannot be erased");''')
edit(media_cpp,'void NandMediaState::program(PhysicalNandAddress a, const PageData& data) {',
     '''void NandMediaState::program(PhysicalNandAddress a, const PageData& data) {
    if(image_) throw std::logic_error("static read image cannot be programmed");''')
edit(source, 'media_(description_.geometry()),','media_(description_.geometry(),config_.static_read_image),')
edit(source, 'HandoffResult DeviceDriver::try_submit(const LocalTransaction& input,Receiver receiver,AcceptanceObserver acceptance) {',
     '''HandoffResult DeviceDriver::try_submit(const LocalTransaction& input,Receiver receiver,AcceptanceObserver acceptance) {
    if(config_.static_read_image && input.command.op!=Op::Read)
        throw std::invalid_argument("static read image only accepts reads");''')
edit(source, '            auto fill=cache_.begin_fill(choice.view.target,media_.read(choice.view.target));',
     '''            PageData image;
            auto fill=cache_.begin_fill(choice.view.target,media_.sample(choice.view.target,image));''')
edit('src/runtime/read_path.cpp','    const auto* page=media_.read(address->physical());',
     '''    PageData image;
    const auto* page=media_.sample(address->physical(),image);''')

# StaticBurstStream shares the same event queue and resource owners for the
# restricted static read workload. All other code keeps the public interfaces.
edit(driver,'class DeviceDriver : public IHostPort {',
     '''class DeviceDriver : public IHostPort {
    friend class StaticBurstStream;''')
edit('include/hbf_eventlab/host/host_driver.hpp','class HostDriver {',
     '''class HostDriver {
    friend class StaticBurstStream;''')
