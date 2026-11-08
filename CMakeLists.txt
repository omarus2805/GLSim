cmake_minimum_required(VERSION 3.16)
project(D3Q19LBM LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find vcpkg dependencies
find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(glad CONFIG REQUIRED)
find_package(assimp CONFIG REQUIRED)

# Collect all your source files (this will automatically grab your stb.cpp and main.cpp)
file(GLOB_RECURSE SOURCES "src/*.cpp" "src/*.c" "third_party/*.cpp" "third_party/*.c")

add_executable(D3Q19LBM ${SOURCES})

# Tell the compiler to allow experimental GLM features
target_compile_definitions(D3Q19LBM PRIVATE GLM_ENABLE_EXPERIMENTAL)

# Tell CMake to look in the src folder for stb.h and your other headers
target_include_directories(D3Q19LBM PRIVATE src third_party)

# Link the libraries
target_link_libraries(D3Q19LBM PRIVATE 
    glfw 
    glm::glm 
    glad::glad
    assimp::assimp
)

# Copy shaders to the build folder
add_custom_command(TARGET D3Q19LBM POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_SOURCE_DIR}/shaders $<TARGET_FILE_DIR:D3Q19LBM>/shaders
)