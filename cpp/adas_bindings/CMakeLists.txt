add_library(adas_native SHARED
    src/c_api.cpp
)
add_library(adas::native ALIAS adas_native)

target_include_directories(adas_native
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(adas_native
    PRIVATE
        adas::core
        adas::safety
        adas::control
        adas_compile_options
)
set_target_properties(adas_native PROPERTIES
    OUTPUT_NAME "adas_native"
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
