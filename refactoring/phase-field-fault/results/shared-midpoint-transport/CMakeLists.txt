cmake_minimum_required(VERSION 3.13.4)
find_package(Aspect 3.1 REQUIRED HINTS ${Aspect_DIR})
DEAL_II_INITIALIZE_CACHED_VARIABLES()
project(midpoint_receivers)
add_library(midpoint_receivers SHARED receivers.cc)
ASPECT_SETUP_PLUGIN(midpoint_receivers)

# The mature and mixed-composition checks run through the existing ASPECT test plugins.
foreach(plugin fixed_fault dg_stress_transport dg_stress_spin_order explicit_dg_compositions)
  add_library(${plugin} SHARED "${CMAKE_CURRENT_SOURCE_DIR}/../../../../tests/${plugin}.cc")
  ASPECT_SETUP_PLUGIN(${plugin})
endforeach()
