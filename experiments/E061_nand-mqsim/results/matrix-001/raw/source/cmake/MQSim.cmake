# Build only the required upstream components. Never invoke the vendor build scripts.
set(mqsim_root "${PROJECT_SOURCE_DIR}/vendor/MQSim")
file(READ "${PROJECT_SOURCE_DIR}/pins.json" deps)
string(JSON mqsim_commit GET "${deps}" MQSim commit)
find_package(Git REQUIRED)
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${mqsim_root}" rev-parse HEAD
    OUTPUT_VARIABLE actual OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE rc)
if(rc OR NOT actual STREQUAL mqsim_commit)
  message(FATAL_ERROR "Missing or mismatched MQSim. Run python3 bootstrap.py before configuring.")
endif()
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${mqsim_root}" status --porcelain
    OUTPUT_VARIABLE changes RESULT_VARIABLE rc)
if(rc OR changes)
  message(FATAL_ERROR "MQSim checkout is not pristine")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/pins.json")
set(mqsim_files
  sim/Engine.cpp sim/EventTree.cpp utils/XMLWriter.cpp utils/Logical_Address_Partitioning_Unit.cpp
  nvm_chip/flash_memory/Block.cpp nvm_chip/flash_memory/Die.cpp nvm_chip/flash_memory/Plane.cpp
  nvm_chip/flash_memory/Physical_Page_Address.cpp nvm_chip/flash_memory/Flash_Chip.cpp
  ssd/TSU_Base.cpp ssd/Flash_Transaction_Queue.cpp ssd/Queue_Probe.cpp ssd/NVM_Transaction_Flash.cpp
  ssd/NVM_Transaction_Flash_RD.cpp ssd/NVM_Transaction_Flash_WR.cpp ssd/NVM_Transaction_Flash_ER.cpp
  ssd/NVM_PHY_Base.cpp ssd/NVM_PHY_ONFI.cpp ssd/NVM_PHY_ONFI_NVDDR2.cpp ssd/Stats.cpp
  ssd/ONFI_Channel_Base.cpp ssd/ONFI_Channel_NVDDR2.cpp)
list(TRANSFORM mqsim_files PREPEND "${mqsim_root}/src/")
add_library(mqsim_vendor STATIC ${mqsim_files})
# Upstream Flash_Transaction_Queue uses the pre-C++20 void list::remove API.
set_target_properties(mqsim_vendor PROPERTIES CXX_STANDARD 17)
target_include_directories(mqsim_vendor SYSTEM PUBLIC "${mqsim_root}/src")
add_library(mqsim_nand STATIC src/mqsim_nand.cpp)
target_link_libraries(mqsim_nand PRIVATE mqsim_vendor)
