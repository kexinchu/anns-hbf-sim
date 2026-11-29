#pragma once
#include <cstdint>
#include <stdexcept>

// mac32-v1 is an explicit throughput assumption, NOT a calibrated HAVEN model.
// 32 lanes, 1 GHz; each lane completes one squared-L2 coordinate per cycle.
// Pad each vector separately. No inter-vector lane packing, setup, reduction,
// SRAM-port, or pipeline-fill cost is inferred from the paper's MAC count.
inline std::uint64_t haven_mac32_v1(unsigned candidates, unsigned dimensions) {
 if (!candidates || candidates > 1024 ||
     (dimensions != 100 && dimensions != 128 && dimensions != 768))
  throw std::invalid_argument("unsupported mac32-v1 workload");
 return std::uint64_t(candidates) * ((dimensions + 31) / 32) * 1000;
}
