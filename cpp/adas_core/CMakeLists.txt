add_library(adas_core INTERFACE)
add_library(adas::core ALIAS adas_core)

target_include_directories(adas_core
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(adas_core INTERFACE adas_compile_options)

if(BUILD_TESTING)
    add_executable(adas_core_test test/core_test.cpp)
    target_link_libraries(adas_core_test PRIVATE adas::core)
    add_test(NAME adas_core_test COMMAND adas_core_test)
endif()
