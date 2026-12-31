# Keep archived sources at their original locations for old run manifests.
set(archive "${PROJECT_SOURCE_DIR}/experiments/laion-ivf-rabitq")
add_executable(refresh_open "${archive}/refresh_open.cpp")
add_library(anns_fast_read_example MODULE "${archive}/hbf_read_model.cpp")
set_target_properties(anns_fast_read_example PROPERTIES PREFIX "" OUTPUT_NAME hbf_read)
if(BUILD_TESTING)
  add_test(NAME refresh_open_contract COMMAND refresh_open --self-test)
  set_tests_properties(refresh_open_contract PROPERTIES LABELS example)
endif()
