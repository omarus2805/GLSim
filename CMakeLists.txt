cmake_minimum_required(VERSION 3.16)
project(D3Q19LBM LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find vcpkg dependencies
find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(assimp CONFIG REQUIRED)
find_package(imgui CONFIG REQUIRED)

# ---------------------------------------------------------
# GLAD: compile as a separate C static library
# ---------------------------------------------------------
add_library(glad STATIC third_party/glad.c)
set_target_properties(glad PROPERTIES LINKER_LANGUAGE C)

# By exposing "third_party", CMake allows glad.c to find <glad/glad.h>
target_include_directories(glad PUBLIC third_party)

# ---------------------------------------------------------
# EXECUTABLE 1: The Main LBM Simulation
# ---------------------------------------------------------
file(GLOB_RECURSE ALL_SOURCES "src/*.cpp" "src/*.c" "third_party/*.cpp" "third_party/*.c")

# Exclude launcher_main.cpp from the main app
list(FILTER ALL_SOURCES EXCLUDE REGEX ".*src/launcher_main.*")
# Exclude glad.c from the GLOB so we don't compile it twice
list(FILTER ALL_SOURCES EXCLUDE REGEX ".*glad\\.c")

add_executable(D3Q19LBM ${ALL_SOURCES})

target_compile_definitions(D3Q19LBM PRIVATE GLM_ENABLE_EXPERIMENTAL)
target_include_directories(D3Q19LBM PRIVATE src third_party)

target_link_libraries(D3Q19LBM PRIVATE
    glad
    glfw
    glm::glm
    assimp::assimp
    imgui::imgui
    opengl32
)

add_custom_command(TARGET D3Q19LBM POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_SOURCE_DIR}/shaders $<TARGET_FILE_DIR:D3Q19LBM>/shaders
)

# ---------------------------------------------------------
# EXECUTABLE 2: The ImGui Launcher
# ---------------------------------------------------------
add_executable(Launcher src/launcher_main.cpp)

target_compile_definitions(Launcher PRIVATE GLM_ENABLE_EXPERIMENTAL)
target_include_directories(Launcher PRIVATE src third_party)

target_link_libraries(Launcher PRIVATE
    glad
    glfw
    glm::glm
    imgui::imgui
    opengl32
)

# --- Copy models folder to build directory ---
add_custom_command(TARGET D3Q19LBM POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_SOURCE_DIR}/models $<TARGET_FILE_DIR:D3Q19LBM>/models
)

add_custom_command(TARGET Launcher POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_SOURCE_DIR}/models $<TARGET_FILE_DIR:Launcher>/models
)