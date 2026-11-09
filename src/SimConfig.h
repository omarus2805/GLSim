// ---------------------------------------------------------------------------
// SimConfig.h  -  every setting of one simulation run, shared by the launcher (GUI) and the solver (SimGL).
//
// A config is a plain text file ("key = value" per line, '#' starts a comment). Presets are such files
// in <project>/presets/*.preset; the launcher edits them and hands the chosen one to SimGL with --config.
// Header-only, STL only (no OpenGL / glm), so both programs can include it.
// ---------------------------------------------------------------------------
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace simcfg {

    namespace fs = std::filesystem;

    inline std::string trim(const std::string& s)
    {
        size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return "";
        size_t b = s.find_last_not_of(" \t\r\n");
        return s.substr(a, b - a + 1);
    }

    struct SimConfig
    {
        // ---- identity ----
        std::string name = "custom";
        bool        builtin = false;               // shipped preset: the launcher will not overwrite it (use "Save as new")

        // ---- model (path relative to the project root, or absolute) ----
        std::string model = "models/sphere/sphere.fbx";
        float rotX = 0.0f, rotY = 0.0f, rotZ = 0.0f;   // degrees, applied before voxelising (the flow runs along +x)

        // ---- domain / resolution ----
        int   carCells = 20;      // cells along the body's longest dimension
        float upstream = 3.0f;    // margins in body lengths
        float downstream = 6.0f;
        float side = 3.0f;
        float above = 3.0f;
        int   groundGap = 60;      // cells between the body and the floor
        int   slipMask = 15;      // free-slip walls: 1 floor, 2 ceiling, 4 side z=0, 8 side z=max; 0 = all no-slip
        int   vramBudgetMB = 4096; // the grid is coarsened automatically to fit (about 115 B per node)
        float estH = 1.0f;         // body height / length and width / length: ONLY used for the node estimate in the launcher
        float estW = 1.0f;

        // ---- flow ----
        float uInlet = 0.05f;      // lattice units; keep well below ~0.1
        float omega = 1.5209f;    // 1/tau
        bool  uniformStart = true; // start in uniform flow (no inlet ramp)
        int   rampSteps = 2000;    // only used when uniformStart is off
        bool  emptyTunnel = false; // same tunnel without the body (reads the clean approach velocity)

        // ---- collision / stability ----
        int   collision = 2;       // 0 BGK, 1 BGK+Smagorinsky, 2 regularized+Smagorinsky, 3 MRT(+Smagorinsky)
        float smagorinskyCs = 0.10f;
        bool  mrtMagic = false;    // MRT only: odd rates follow omega so the bounce-back wall sits at the halfway point
        float uLimit = 0.25f;      // stability guard: cap on |u|
        int   spongeCells = 40;
        float spongeRate = 0.10f;

        // ---- voxel clean-up ----
        bool sealCavities = true; // fill the inside of leaky meshes
        int  closeGapPasses = 2;   // close 1-2 cell fluid slots (0 = off)

        // ---- measurement ----
        int    avgWindowSteps = 2000;
        int    settleSteps = 6000;          // steps (after the inlet ramp) until the solution has settled: Cd / Cl / Cs are only reported after this
        int    stepsPerFrame = 10;
        double cdRef = 0.0;                 // reference Cd for the [ref] line (0 = none)

        // -----------------------------------------------------------------------------------------------
        template <class F> void visit(F&& f)
        {
            f("name", name); f("builtin", builtin);
            f("model", model); f("rot_x", rotX); f("rot_y", rotY); f("rot_z", rotZ);
            f("car_cells", carCells); f("upstream", upstream); f("downstream", downstream); f("side", side); f("above", above);
            f("ground_gap", groundGap); f("slip_mask", slipMask); f("vram_budget_mb", vramBudgetMB); f("est_height", estH); f("est_width", estW);
            f("u_inlet", uInlet); f("omega", omega); f("uniform_start", uniformStart); f("ramp_steps", rampSteps); f("empty_tunnel", emptyTunnel);
            f("collision", collision); f("smagorinsky_cs", smagorinskyCs); f("mrt_magic", mrtMagic); f("u_limit", uLimit);
            f("sponge_cells", spongeCells); f("sponge_rate", spongeRate);
            f("seal_cavities", sealCavities); f("close_gap_passes", closeGapPasses);
            f("avg_window_steps", avgWindowSteps); f("settle_steps", settleSteps); f("steps_per_frame", stepsPerFrame); f("cd_ref", cdRef);
        }

        std::string toText() const
        {
            SimConfig c = *this;
            std::ostringstream os;
            os << "# SimGL run configuration (edited by the launcher; plain text, safe to edit by hand)\n";
            c.visit([&](const char* key, auto& v) {
                using T = std::decay_t<decltype(v)>;
                os << key << " = ";
                if constexpr (std::is_same_v<T, bool>) os << (v ? 1 : 0);
                else if constexpr (std::is_floating_point_v<T>) os << std::setprecision(9) << v;
                else os << v;
                os << "\n";
                });
            return os.str();
        }

        bool save(const fs::path& path) const
        {
            std::error_code ec;
            if (path.has_parent_path()) fs::create_directories(path.parent_path(), ec);
            std::ofstream f(path, std::ios::binary);
            if (!f) return false;
            f << toText();
            return (bool)f;
        }

        static bool load(const fs::path& path, SimConfig& out)
        {
            std::ifstream f(path, std::ios::binary);
            if (!f) return false;
            std::map<std::string, std::string> kv;
            std::string line;
            while (std::getline(f, line)) {
                const size_t hash = line.find('#');
                if (hash != std::string::npos) line = line.substr(0, hash);
                const size_t eq = line.find('=');
                if (eq == std::string::npos) continue;
                kv[trim(line.substr(0, eq))] = trim(line.substr(eq + 1));
            }
            SimConfig c;
            c.visit([&](const char* key, auto& v) {
                auto it = kv.find(key);
                if (it == kv.end()) return;
                using T = std::decay_t<decltype(v)>;
                try {
                    if constexpr (std::is_same_v<T, std::string>) v = it->second;
                    else if constexpr (std::is_same_v<T, bool>)   v = (std::stoi(it->second) != 0);
                    else if constexpr (std::is_integral_v<T>)     v = (T)std::stol(it->second);
                    else                                          v = (T)std::stod(it->second);
                }
                catch (...) { /* keep the default for an unreadable value */ }
                });
            // older files stored the settle time in body lengths of flow: convert it to steps
            auto sbl = kv.find("settle_body_lengths");
            if (sbl != kv.end() && kv.find("settle_steps") == kv.end()) { try { c.settleSteps = c.autoSettleSteps(std::stod(sbl->second)); } catch (...) {} }
            out = c;
            return true;
        }

        // ---- derived quantities --------------------------------------------------------------------
        double nu()       const { return (1.0 / omega - 0.5) / 3.0; }
        double tau()      const { return 1.0 / omega; }
        double bodyCells() const { return carCells + 1; }                 // the voxel body spans carCells+1 nodes
        double Re()       const { return nu() > 0.0 ? uInlet * bodyCells() / nu() : 0.0; }
        double Mach()     const { return uInlet * std::sqrt(3.0); }
        double stepsPerBodyLength() const { return uInlet > 1e-6f ? bodyCells() / uInlet : 0.0; }     // steps for the flow to pass one body length
        int autoSettleSteps(double bodyLengths = 15.0) const { return (int)std::lround(bodyLengths * stepsPerBodyLength()); }
        static float omegaForRe(double Re, int carCells, float uInlet)
        {
            const double nu = uInlet * (carCells + 1) / std::max(1e-9, Re);
            return (float)(1.0 / (3.0 * nu + 0.5));
        }

        struct Estimate { long long NX = 0, NY = 0, NZ = 0; double nodes = 0.0; double cells = 0.0; bool coarsened = false; double gbytes = 0.0; };
        // Same sizing loop as makeDomain() in Voxelizer.h, in units of the requested cell size.
        Estimate estimate() const
        {
            Estimate e;
            const double L = std::max(4, carCells);
            const double maxNodes = (double)vramBudgetMB * 1.0e6 / 115.0;
            double dx = 1.0;
            for (int it = 0; it < 200; ++it) {
                const double ex = (upstream + 1.0 + downstream) * L;
                const double ey = groundGap * dx + estH * L + above * L;
                const double ez = (2.0 * side + estW) * L;
                e.NX = (long long)std::ceil(ex / dx) + 1; e.NY = (long long)std::ceil(ey / dx) + 1; e.NZ = (long long)std::ceil(ez / dx) + 1;
                e.nodes = (double)e.NX * e.NY * e.NZ;
                if (e.nodes <= maxNodes) break;
                dx *= std::cbrt(e.nodes / maxNodes) * 1.02;
            }
            e.cells = L / dx;
            e.coarsened = dx > 1.0001;
            e.gbytes = e.nodes * 96.0 / 1.0e9;
            return e;
        }

        static const char* collisionName(int m)
        {
        switch (m) { case 0: return "BGK"; case 1: return "BGK + Smagorinsky"; case 2: return "Regularized + Smagorinsky"; default: return "MRT (+ Smagorinsky)"; }
        }
    };

    // The presets that used to be hard-coded in main.cpp. The launcher writes them to presets/ on first start.
    inline std::vector<SimConfig> builtinPresets()
    {
        struct Row { const char* name; const char* model; float estH, estW; int cells; float up, down, side, above; int gap, slip; float omega; int ramp, avg, steps; int collision; double cdRef; };
        static const char* kSphere = "models/sphere/sphere.fbx";
        static const char* kCar = "models/car/car.fbx";
        const Row rows[] = {
            { "sphere Re~7",            kSphere, 1.0f, 1.0f, 20, 3.0f, 6.0f, 3.0f, 3.0f,  60, 15, 1.0526f, 2000, 2000, 10,  3, 5.45 },
            { "sphere Re~20",           kSphere, 1.0f, 1.0f, 20, 3.0f, 6.0f, 3.0f, 3.0f,  60, 15, 1.5209f, 2000, 2000, 10,  3, 2.69 },
            { "car preview Re~77",      kCar,    0.35f, 0.45f, 64, 1.5f, 3.0f, 1.0f, 1.0f,   2, 14, 1.6000f, 2000, 3000, 10, -1, 0.0 },
            { "car higher Re~170",      kCar,    0.35f, 0.45f, 64, 1.5f, 3.0f, 1.0f, 1.0f,   3, 14, 1.8000f, 3000, 3000, 10, -1, 0.0 },
            { "sphere Re~100",          kSphere, 1.0f, 1.0f, 24, 3.0f, 6.0f, 3.0f, 3.0f,  72, 15, 1.8605f, 2500, 2500, 10, -1, 1.09 },
            { "car LES Re~1300 (exp.)", kCar,    0.35f, 0.45f, 64, 1.5f, 3.0f, 1.0f, 1.0f,   3, 14, 1.9700f, 3000, 4000, 10, -1, 0.0 },
            { "sphere Re~20 big box",   kSphere, 1.0f, 1.0f, 20, 5.0f, 6.0f, 5.0f, 5.0f, 100, 15, 1.5209f, 2000, 2000, 10,  3, 2.69 },
            { "sphere Re~20 16 cells",  kSphere, 1.0f, 1.0f, 16, 3.0f, 6.0f, 3.0f, 3.0f,  48, 15, 1.5936f, 2000, 2000, 10,  3, 2.69 },
            { "sphere Re~20 24 cells",  kSphere, 1.0f, 1.0f, 24, 3.0f, 6.0f, 3.0f, 3.0f,  72, 15, 1.4545f, 3000, 3000, 10,  3, 2.69 },
            { "sphere Re~20 32 cells",  kSphere, 1.0f, 1.0f, 32, 3.0f, 6.0f, 3.0f, 3.0f,  96, 15, 1.3378f, 4000, 4000, 10,  3, 2.69 },
            { "sphere Re~20 40 cells",  kSphere, 1.0f, 1.0f, 40, 3.0f, 6.0f, 3.0f, 3.0f, 120, 15, 1.2384f, 5000, 5000, 10,  3, 2.69 },
        };
        std::vector<SimConfig> out;
        for (const Row& r : rows) {
            SimConfig c;
            c.name = r.name; c.builtin = true; c.model = r.model; c.estH = r.estH; c.estW = r.estW;
            c.carCells = r.cells; c.upstream = r.up; c.downstream = r.down; c.side = r.side; c.above = r.above;
            c.groundGap = r.gap; c.slipMask = r.slip; c.omega = r.omega; c.rampSteps = r.ramp;
            c.avgWindowSteps = r.avg; c.stepsPerFrame = r.steps;
            c.settleSteps = c.autoSettleSteps(15.0);      // 15 body lengths of flow
            c.cdRef = r.cdRef;
            if (r.collision == 3) { c.collision = 3; c.smagorinskyCs = 0.0f; c.mrtMagic = true; }
            else { c.collision = 2; c.smagorinskyCs = 0.10f; c.mrtMagic = false; }
            out.push_back(c);
        }
        return out;
    }

    // The project root is the folder that contains both "models" and "shaders". Searches 'start' and its parents.
    // Returns an empty path if none is found.
    inline fs::path findProjectRoot(const fs::path& start)
    {
        std::error_code ec;
        fs::path d = start;
        for (int i = 0; i < 7 && !d.empty(); ++i) {
            if (fs::is_directory(d / "models", ec) && fs::is_directory(d / "shaders", ec)) return d;
            if (!d.has_parent_path() || d.parent_path() == d) break;
            d = d.parent_path();
        }
        return fs::path();
    }

    inline std::string sanitizeFileName(const std::string& name)
    {
        std::string s;
        for (char ch : name) s += (std::isalnum((unsigned char)ch) || ch == '-' || ch == '_' || ch == '~' || ch == '.') ? ch : '_';
        if (s.empty()) s = "preset";
        return s;
    }

} // namespace simcfg