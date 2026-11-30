# GLSim

**GLSim** (or `D3Q19LBM` in the build files) is a GPU accelerated Lattice Boltzmann solver. It runs D3Q19 model in C++ with OpenGL compute shaders to evaluate grid generation, voxelization and simulation steps.It also comes with a GUI launcher which is needed to properly set up the simulation and view results.
* **D3Q19 LBM Solver** – In place "AA" streaming along with multiple collision modes like BGK, Smagorisky, regularized and MRT.
* **3D Model Support** – Supports 3D mesh loading via Assimp.
* **Real-Time Visualization** – Color mapped slice planes for speed, vorticity and pressure.
* **Aerodynamic Coefficients** – Evaulates drag, lift and side-force.
* **GUI Launcher** – Dear ImGui launcher for tweaking all simulation settings and supports custom presets.

## Dependencies

`vcpkg` is required to install the libraries:

| Library | Purpose |
| --- | --- |
| `glfw3` | Makes the window and reads your inputs |
| `glm` | Handles basic math for vectors and matrices |
| `glad` | Loads all the OpenGL functions |
| `stb` | Loads image files like textures |
| `assimp` | Imports your 3D mesh files |
| `imgui`  | Builds the GUI launcher |

### Additional Requirements

* CMake 3.16 or higher
* A compiler that works with C++17
* OpenGL 4.3 or higher (Required for compute shaders)

## Building

1. **Install `vcpkg**` (skip this if you already have it):

```bash
   git clone https://github.com/microsoft/vcpkg.git
   ./vcpkg/bootstrap-vcpkg.sh      # Linux/macOS
   .\vcpkg\bootstrap-vcpkg.bat     # Windows

```

2. **Clone the repository**:

```bash
git clone https://github.com/omarus2805/GLSim.git
cd GLSim

```

3. **Configure and build with CMake** point it to `vcpkg` toolchain by replacing (path to vcpkg folder) with the actual path on your system:

```bash
cmake -B build -S . -DCMAKE_TOOLCHAIN_FILE=(path to vcpkg folder)/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release

```

4. **Run**: You will find two programs inside the `build/Release` folder:

* `Launcher` – Launcher GUI.
* `D3Q19LBM` – The main solver program.

## Usage

### GUI Launcher (Recommended)

Start `Launcher` (or `Launcher.exe` if you are on Windows):

* **Setup tab** – Pick a preset & 3D model from `models/`, and change your run settings 
* **Results tab** – Watch the simulation log update live, along with any results you need.
* **Run** – Hit **Run** to start `D3Q19LBM` with the settings you picked. The app makes a `runs/<run_name>/` folder that holds your `config.ini` and `log.txt` files.


### Presets and Models

* **Presets** live in `presets/`, and you can make and save new presets from launcher.
* **3D models** stay in `models/`, though you can point the launcher to a different folder while it is running.

## Project Structure

```text
GLSim/
├── models/             # 3D model files (STL, OBJ, etc.)
├── presets/            # Simulation preset configurations
├── shaders/            # GLSL compute and rendering shaders
├── src/                # C++ source code
├── third_party/        # GLAD and other bundled third-party code
├── CMakeLists.txt
├── vcpkg.json
└── README.md

```

## Configuration

The launcher writes a new `config.ini` file each time you start a run. Here are the main settings in that file:

* **Domain**: The `NX`, `NY`, and `NZ` sizes of the grid.
* **Flow**: The inlet speed, ramp steps, and sponge layer options.
* **Collision**: The `omega` value, the collision mode (`BGK`, `Smagorinsky`, regularized, or `MRT`), and the Smagorinsky constant.
* **Model**: The file path to your 3D model and the voxel grid size.
* **Output**: The name of the run and how much detail goes into the log.

## License

There is no license file in this repo right now. You should ask the owner about licensing before you use this code in a public or paid project.

## Acknowledgments

* Built around the D3Q19 Lattice Boltzmann model and GPU-LBM methods.
* Uses [GLFW](https://www.glfw.org/), [GLM](https://github.com/g-truc/glm), [GLAD](https://github.com/Dav1dde/glad), [Assimp](https://www.assimp.org/), [stb](https://github.com/nothings/stb), and [Dear ImGui](https://github.com/ocornut/imgui).
* Compute-shader streaming and collision use the in-place "AA" pattern.
