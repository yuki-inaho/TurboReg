cmake_minimum_required(VERSION 3.10)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

file(GLOB TURBOREG_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_SOURCE_DIR}/turboreg/src/*.cpp
)

pybind11_add_module(turboreg_gpu MODULE
    ${TURBOREG_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/pybinding.cpp
)

target_include_directories(turboreg_gpu PRIVATE
    ${CMAKE_SOURCE_DIR}/turboreg/include
    ${TORCH_INCLUDE_DIRS}
)

target_link_libraries(turboreg_gpu PRIVATE Eigen3::Eigen ${TORCH_LIBRARIES})
