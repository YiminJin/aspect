cmake_minimum_required(VERSION 3.13.4)
find_package(Aspect 3.1 REQUIRED HINTS ${Aspect_DIR} $ENV{ASPECT_DIR})
DEAL_II_INITIALIZE_CACHED_VARIABLES()
project(cut_audit)

# The active hold begins at the same time for all three laws. Its step
# number and duration depend on the controller. Keep the Stage 14 checks.
set(observer "${CMAKE_CURRENT_SOURCE_DIR}/../stationary-cut-integration/audit.cc")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${observer}")
file(READ "${observer}" source)
string(REPLACE "old.step==8 && 2*system.h==.5/512" "old.time==8*(.5/512)" source "${source}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/audit.cc" "${source}")
add_library(cut_audit SHARED "${CMAKE_CURRENT_BINARY_DIR}/audit.cc")
ASPECT_SETUP_PLUGIN(cut_audit)
