cmake_minimum_required(VERSION 3.15)
find_package(Aspect 3.1 REQUIRED HINTS ${Aspect_DIR})
deal_ii_initialize_cached_variables()
project(inclined_equilibrium LANGUAGES CXX)

# Reuse just the two local 12D functions. The horizontal Midpoint class
# depends on that test's global pressure/section assembly and history.
set(age "${CMAKE_CURRENT_SOURCE_DIR}/../normal-cut-midpoint-age/midpoint.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${age}")
file(READ "${age}" text)
string(FIND "${text}" "  struct Aging" first)
string(FIND "${text}" "  struct Midpoint" last)
math(EXPR length "${last}-${first}")
string(SUBSTRING "${text}" ${first} ${length} functions)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/aging.h" "${functions}")

add_library(inclined SHARED material.cc)
aspect_setup_plugin(inclined)
target_link_libraries(inclined quadmath)
target_include_directories(inclined PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
