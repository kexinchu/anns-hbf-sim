"""Optional wall-time scopes for page-service diagnosis; never simulated time."""
edit('include/hbf_eventlab/diagnostics/runtime_profile.hpp','DevicePump, Count','DevicePump, TryCache, ExecuteMedia, QueueResponses, StartResponse, Count')
edit('src/diagnostics/runtime_profile.cpp','"read_wakeup","device_pump"};','"read_wakeup","device_pump","try_cache","execute_media","queue_responses","start_response"};')
for sig,region in [('bool DeviceDriver::try_cache(Transaction& t) {','TryCache'),('void DeviceDriver::execute_media(ChannelId ch) {','ExecuteMedia'),('void DeviceDriver::queue_responses(ChannelId ch) {','QueueResponses'),('void DeviceDriver::start_response(ChannelId ch) {','StartResponse')]:
 edit('src/runtime/device_driver.cpp',sig,sig+'\n    RuntimeScope wall_scope(signals_.runtime_profile(),RuntimeRegion::'+region+');')
