cmake_minimum_required(VERSION 3.13.4)
find_package(Aspect 3.1 REQUIRED HINTS ${Aspect_DIR} $ENV{ASPECT_DIR})
DEAL_II_INITIALIZE_CACHED_VARIABLES()
project(cut_audit)
# Reuse the Stage 14 observer verbatim except for the physical coordinate
# conversion on the uniform N by N grid. Only the test plugin is compiled.
set(observer "${CMAKE_CURRENT_SOURCE_DIR}/../stationary-cut-integration/audit.cc")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${observer}")
file(READ "${observer}" source)
string(REPLACE "element.unit_support_point(index)/16."
       "element.unit_support_point(index)/double(system.material.stationary_layout()->lines[0].size()-1)" source "${source}")
string(REPLACE "velocity ? 32 : 16"
       "(velocity ? 2 : 1)*(system.material.stationary_layout()->lines[0].size()-1)" source "${source}")
string(REPLACE "point.unit/16." "point.unit/double(layout.lines[0].size()-1)" source "${source}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/audit.cc" "${source}")
add_library(cut_audit SHARED "${CMAKE_CURRENT_BINARY_DIR}/audit.cc")
ASPECT_SETUP_PLUGIN(cut_audit)
