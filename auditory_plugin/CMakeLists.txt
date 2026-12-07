cmake_minimum_required(VERSION 3.16)
project(osimAuditory)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenSim REQUIRED)

add_library(osimAuditory SHARED
    BinauralAuditorySensor.cpp
    BinauralAuditorySensor.h
    AuditoryAcousticCore.h
    RegisterTypes_osimAuditory.cpp
    RegisterTypes_osimAuditory.h
    osimAuditoryDLL.h
)

target_compile_definitions(osimAuditory PRIVATE OSIMAUDITORY_EXPORTS)
target_include_directories(osimAuditory PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(osimAuditory ${OpenSim_LIBRARIES})

if(MSVC)
    target_compile_options(osimAuditory PRIVATE /O2 /Ob3 /arch:AVX2 /GL /EHsc)
    set_target_properties(osimAuditory PROPERTIES LINK_FLAGS "/LTCG")
else()
    target_compile_options(osimAuditory PRIVATE -O3 -march=native -flto)
    set_target_properties(osimAuditory PROPERTIES LINK_FLAGS "-flto")
endif()
