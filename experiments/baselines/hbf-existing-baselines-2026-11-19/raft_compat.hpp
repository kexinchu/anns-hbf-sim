#pragma once
#include <raft/core/resource/device_memory_resource.hpp>
namespace raft::resource {
inline auto get_workspace_resource_ref(resources const& h) {
  return rmm::device_async_resource_ref{*get_workspace_resource(h)};
}
inline auto get_large_workspace_resource_ref(resources const& h) {
  return rmm::device_async_resource_ref{*get_large_workspace_resource(h)};
}
}
