from pathlib import Path
src=Path('cuvs-26.02.00/cpp/src/neighbors/detail/cagra')
s=(src/'search_multi_cta_kernel-inl.cuh').read_text();dev=(src/'device_common.hpp').read_text()
def replace(s,a,b):
    assert a in s,a[:100]
    return s.replace(a,b)
Path('search_plain.cuh').write_text(s.replace('namespace multi_cta_search','namespace multi_cta_plain'))
# Timing is mutually exclusive with traffic logging. All timing statistics are warp-observed,
# not additive request wall time. No barriers are added to the original traversal.
t=s.replace('namespace multi_cta_search','namespace multi_cta_stage')
t=replace(t,'#include "device_common.hpp"','#include "device_stage.cuh"')
t=replace(t,'  using DATA_T     = typename DATASET_DESCRIPTOR_T::DATA_T;','  __shared__ unsigned long long phase_acc[32][NSTAGE];\n  StageClock pc(phase_acc[threadIdx.x>>5]);\n  using DATA_T     = typename DATASET_DESCRIPTOR_T::DATA_T;')
t=t.replace('__syncthreads();','pc.sync();')
t=replace(t,'  // compute distance to randomly selecting nodes','  pc.mark(1);\n  // compute distance to randomly selecting nodes')
t=replace(t,'device::compute_distance_to_random_nodes','device_stage::compute_distance_to_random_nodes')
t=replace(t,'                                           num_blocks);','                                           num_blocks, pc);')
t=replace(t,'    _CLK_START();\n    if (threadIdx.x < 32) {\n      // [1st warp] Topk','    pc.mark(2);\n    _CLK_START();\n    if (threadIdx.x < 32) {\n      // [1st warp] Topk')
t=replace(t,'      // [1st warp] Pick up a next parent','      pc.mark(3);\n      // [1st warp] Pick up a next parent')
t=replace(t,'      // [Other warps] Reset visited hashmap','      pc.mark(4);\n      // [Other warps] Reset visited hashmap')
t=replace(t,'    for (unsigned i = threadIdx.x; i < result_buffer_size_32; i += blockDim.x) {','    pc.mark(4);\n    for (unsigned i = threadIdx.x; i < result_buffer_size_32; i += blockDim.x) {')
t=replace(t,'device::compute_distance_to_child_nodes','device_stage::compute_distance_to_child_nodes')
t=replace(t,'      result_buffer_size_32);','      result_buffer_size_32, pc);')
t=replace(t,'    // Check the state of the nodes','    pc.mark(4);\n    // Check the state of the nodes')
t=replace(t,'  // Output search results (1st warp only).','  pc.mark(9);\n  // Output search results (1st warp only).')
t=replace(t,'  if (threadIdx.x == 0 && cta_id == 0 && num_executed_iterations != nullptr) {','  pc.finish(iter+1);\n  if (threadIdx.x == 0 && cta_id == 0 && num_executed_iterations != nullptr) {')
d=dev.replace('namespace device {','namespace device_stage {')
d=replace(d,'  const uint32_t block_id   = 0,\n  const uint32_t num_blocks = 1)','  const uint32_t block_id,\n  const uint32_t num_blocks, StageClock& pc)')
d=replace(d,'      const auto norm2 = dataset_desc.compute_distance(seed_index, valid_i);','      pc.mark(7);\n      const auto norm2 = dataset_desc.compute_distance(seed_index, valid_i);\n      pc.mark(4);')
d=replace(d,'  const int max_result_position     = 0)','  const int max_result_position, StageClock& pc)')
d=replace(d,'int* __restrict__ result_position = nullptr','int* __restrict__ result_position')
d=replace(d,'  // Read child indices of parents','  pc.mark(5);\n  // Read child indices of parents')
d=replace(d,'    if (child_id != invalid_index) {','    pc.mark(6);\n    if (child_id != invalid_index) {')
d=replace(d,'  // Compute the distance to child nodes','  pc.mark(7);\n  // Compute the distance to child nodes')
d=d.replace('__syncthreads();','pc.sync();')
Path('search_stage.cuh').write_text(t);Path('device_stage.cuh').write_text(d)
# Logical traffic audit: actual requested vector IDs and neighbor rejection counts.
t=s.replace('namespace multi_cta_search','namespace multi_cta_traffic')
t=replace(t,'#include "device_common.hpp"','#include "device_traffic.cuh"')
t=replace(t,'  using DATA_T     = typename DATASET_DESCRIPTOR_T::DATA_T;','  if(threadIdx.x<4)visit_counts[(blockIdx.x+gridDim.x*blockIdx.y)*4+threadIdx.x]=0;\n  using DATA_T     = typename DATASET_DESCRIPTOR_T::DATA_T;')
t=t.replace('device::compute_distance_to_random_nodes','device_traffic::compute_distance_to_random_nodes').replace('device::compute_distance_to_child_nodes','device_traffic::compute_distance_to_child_nodes')
d=dev.replace('namespace device {','namespace device_traffic {')
d=replace(d,'      const auto norm2 = dataset_desc.compute_distance(seed_index, valid_i);','      if(valid_i && (threadIdx.x & ((1u<<team_size_bits)-1u))==0)log_visit(seed_index);\n      const auto norm2 = dataset_desc.compute_distance(seed_index, valid_i);')
d=replace(d,'    if (child_id != invalid_index) {','    if (child_id != invalid_index) {\n      count_event(1);')
d=replace(d,'        child_id = invalid_index;','        count_event(2);child_id = invalid_index;')
d=replace(d,'    const DistanceT child_dist = device::team_sum(','    if(child_id!=invalid_index && lead_lane)log_visit(child_id);\n    const DistanceT child_dist = device::team_sum(')
Path('search_traffic.cuh').write_text(t);Path('device_traffic.cuh').write_text(d)
for verify in [False,True]:
 suffix='cache_verify' if verify else 'cache'
 t=s.replace('namespace multi_cta_search','namespace multi_cta_'+suffix)
 t=t.replace('#include "device_common.hpp"','#include "device_'+suffix+'.cuh"')
 t=t.replace('device::compute_distance_to_random_nodes','device_'+suffix+'::compute_distance_to_random_nodes').replace('device::compute_distance_to_child_nodes','device_'+suffix+'::compute_distance_to_child_nodes')
 d=dev.replace('namespace device {','namespace device_'+suffix+' {')
 d=replace(d,'    const DistanceT child_dist = device::team_sum(','''    const auto entry=score_lookup(dataset_desc.extra_ptr3,child_id,lead_lane,team_size_bits);
    const bool hit=child_id!=invalid_index && uint32_t(entry>>32)==child_id+1;
    const auto cached=__uint_as_float(uint32_t(entry));
    const DistanceT child_dist = device::team_sum(''')
 d=replace(d,'(child_id != invalid_index) ? compute_distance(args, child_id)','(child_id != invalid_index) ? (hit ? (lead_lane ? cached : 0) : compute_distance(args, child_id))')
 check=''
 if verify:check='''    const auto fresh=device::team_sum(child_id!=invalid_index?compute_distance(args,child_id):(lead_lane?raft::upper_bound<DistanceT>():0),team_size_bits);
    if(lead_lane && hit){atomicAdd(&cache_hits,1ULL);if(fresh!=child_dist)atomicAdd(&cache_mismatches,1ULL);}
'''
 d=replace(d,'    // Store the distance',check+'''    if(lead_lane && child_id!=invalid_index && !hit)score_publish(dataset_desc.extra_ptr3,child_id,child_dist);
    // Store the distance''')
 Path('search_'+suffix+'.cuh').write_text(t);Path('device_'+suffix+'.cuh').write_text(d)
