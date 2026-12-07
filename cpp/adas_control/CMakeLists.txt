add_library(adas_control STATIC
    src/longitudinal.cpp
)
add_library(adas::control ALIAS adas_control)

target_include_directories(adas_control
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(adas_control PUBLIC adas::core)

if(BUILD_TESTING)
    add_executable(adas_control_test test/control_test.cpp)
    target_link_libraries(adas_control_test PRIVATE adas::control)
    add_test(NAME adas_control_test COMMAND adas_control_test)
endif()
