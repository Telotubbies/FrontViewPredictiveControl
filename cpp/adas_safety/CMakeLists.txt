add_library(adas_safety STATIC
    src/rss.cpp
)
add_library(adas::safety ALIAS adas_safety)

target_include_directories(adas_safety
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(adas_safety PUBLIC adas::core)

if(BUILD_TESTING)
    add_executable(adas_safety_rss_test test/rss_test.cpp)
    target_link_libraries(adas_safety_rss_test PRIVATE adas::safety)
    add_test(NAME adas_safety_rss_test COMMAND adas_safety_rss_test)
endif()
