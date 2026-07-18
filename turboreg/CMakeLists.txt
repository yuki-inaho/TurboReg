# turboreg lib
add_library(turboreg SHARED
    src/turboreg.cpp
    src/rigid_transform.cpp
    src/core_turboreg_gpu.cpp
    src/utils_pcr.cpp
    src/model_selection.cpp
)

target_include_directories(turboreg
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(turboreg
    PUBLIC
        Eigen3::Eigen
    PRIVATE
        "${TORCH_LIBRARIES}"
)
