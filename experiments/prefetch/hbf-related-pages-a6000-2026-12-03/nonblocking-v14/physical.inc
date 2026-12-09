 auto startwall=std::chrono::steady_clock::now();U sense=20000000;
 EventQueue e;
 hbfsim::physical::hbf::HbfConfig hc;
 // Existing HBXim server profile, explicit 3-stack / 20us sensitivity.
 hc.stacks=3;hc.channels_per_stack=8;hc.dies_per_channel=1;hc.planes_per_die=4;
 hc.blocks_per_plane=4096;hc.pages_per_block=256;hc.page_size_bytes=4096;hc.oob_bytes_per_page=224;
 hc.media_lanes_per_plane=16;hc.subarrays_per_plane=32;hc.page_buffer_banks_per_plane=16;
 hc.t_read_page_ns=double(sense)/1000.;hc.ecc_decode_raw_bandwidth_GBps_per_die=135;
 hc.ecc_encode_raw_bandwidth_GBps_per_die=135;hc.channel_bandwidth_GBps=135;
 hc.hb_io_bandwidth_GBps=1024;hc.tsv_bandwidth_GBps=1096;
 hc.page_read_queue_depth_per_stack=2048;hc.read_buffer_pages=0;hc.page_run_acceleration=false;
 hbfsim::physical::hbf::HbfDevice hbf(hc);
 hbf.prepopulate_read_only_logical_page_range(0,3333334);
 hbfsim::physical::hbm::HbmConfig mem;mem.capacity_bytes=8ull<<30;mem.stacks=4;mem.channels_per_stack=16;mem.pin_rate_Gbps=8;mem.refresh_enabled=false;U hbmbytes=0;
 // Use HBXim's public whole-request HBM issue API; its internal bank/PC
 // scheduler handles bursts. Do not force one active burst per PC in the adapter.
 hbfsim::physical::hbm::HbmDevice hbmdevice(mem);U hbmpending=0;
 auto write_cache=[&](U addr,std::function<void()>complete){
  hbfsim::physical::PhysicalRequest r;r.id="hbm-"+std::to_string(addr);r.tier=hbfsim::physical::Tier::HBM;r.op=hbfsim::physical::Op::Write;r.arrival_ns=double(e.now().value)/1000.;r.addr=addr;r.bytes=4096;r.trace.retain_completion_diagnostics=false;
  auto receipt=hbmdevice.issue(r);need(receipt.finish_ns>=r.arrival_ns&&receipt.logical_bytes==4096,"invalid HBM receipt");hbmbytes+=receipt.physical_bytes;++hbmpending;
  e.schedule_at(Tick{U(std::ceil(receipt.finish_ns*1000.))},EventPhase::Completion,[&,complete]{--hbmpending;complete();});
 };


