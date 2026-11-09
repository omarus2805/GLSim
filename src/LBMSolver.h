// ---------------------------------------------------------------------------
// LBMSolver.h
// Runs lbm_step.comp (D3Q19 in-place "AA" stream + BGK collide, struct-of-arrays) on the
// buffers that LBMGrid::Build() already created, and measures the aerodynamic force on
// the car body (momentum-exchange method) -> Cd, Cl, Cs.
//
//   LBMSolver solver;
//   solver.Init(lbmGrid, 0.05f);          // after lbmGrid.Build()
//   solver.SetBody(voxels);               // frontal area for the coefficients
//   solver.Step(5);                       // every frame
//   float cd = solver.CdAvg();            // running average of recent samples
//   ...
//   solver.Delete();                      // before lbmGrid.Delete()
//
// Buffers
//   flags  : binding 1  (owned by LBMGrid)
//   f_a/f_b: bindings 2/3, ping-pong (owned by LBMGrid)
//   macro  : binding 4  vec4(rho, ux, uy, uz) per node (owned by the solver)
//   force  : binding 6  3 x int32 fixed-point force accumulator (owned by the solver)
//
// Force coefficients
//   F  = sum over body bounce-back links of 2 (f - w) c      (lattice units, force on the body)
//   Cd = 2 Fx / (rho_inf u_inf^2 A),  rho_inf = 1, u_inf = inlet velocity,
//   A  = frontal area = number of (y,z) lattice columns that contain body voxels.
// The voxelised area slightly differs from the CAD area; set solver.frontalArea
// yourself (in lattice cells^2) if you know the real value.
// ---------------------------------------------------------------------------
#pragma once

#include <glad/glad.h>
#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "LBMGrid.h"
#include "Voxelizer.h"

class LBMSolver
{
public:
    struct ForceSample {
        uint64_t step = 0;
        glm::dvec3 force{ 0.0 };           // lattice units, force on the body
        double cd = NAN, cl = NAN, cs = NAN;
    };

    // simulation settings (change at runtime)
    float omega      = 1.6f;    // 1/tau. Plain BGK gets unstable close to 2.0
    float uInlet     = 0.05f;   // target inlet velocity, lattice units (keep < ~0.1)
    int   rampSteps  = 2000;    // inlet velocity ramps 0 -> uInlet over this many steps (smootherstep, no kink)
    int   collisionMode = 2;    // 0 = BGK, 1 = BGK + Smagorinsky, 2 = regularized + Smagorinsky, 3 = MRT + Smagorinsky (see lbm_step.comp)
    float smagorinskyCs = 0.10f;// Smagorinsky constant (0.1 - 0.17); eddy viscosity ~ Cs^2 |S|. Mode 3 with Cs = 0 is pure MRT
                                // (no subgrid model); modes 1 and 2 always apply it.

    // Acoustic sponge at the inlet and outlet (all collision modes). The inlet / outlet boundaries reflect pressure
    // waves almost completely, and they would otherwise ring for 1e5 steps, adding large noise to the force.
    // The layer relaxes the populations toward rho = 1, u = u_inlet with a rate rising quadratically to spongeRate
    // at the boundary plane. Keep it clear of the body (it is capped at a quarter of the tunnel length). 0 = off.
    int   spongeCells = 40;
    float spongeRate  = 0.10f;

    // MRT ghost-moment relaxation rates (collisionMode 3 only). None of them changes the viscosity (that is omega);
    // they only damp non-hydrodynamic modes. Each must stay in (0, 2). d'Humieres 2002 suggests 1.19 / 1.4 / 1.2 / 1.4 / 1.98;
    // the defaults below use a lower s_m, which damps the third-order modes more and so is more forgiving at omega ~ 2.
    //   mrtRateBulk : energy mode -> bulk viscosity  nu_b = 2/9 (1/s - 1/2).  Lower = more sound damping (calms ramp-up waves).
    //   mrtRateEps  : second-order energy mode
    //   mrtRateQ    : third-order energy flux q (also sets how far the bounce-back wall sits from the node)
    //   mrtRatePi   : fourth-order stress mode
    //   mrtRateM    : third-order m_x, m_y, m_z modes
    float mrtRateBulk = 1.19f;
    float mrtRateEps  = 1.40f;
    float mrtRateQ    = 1.20f;
    float mrtRatePi   = 1.40f;
    float mrtRateM    = 1.20f;
    // true = every Step() sets mrtRateQ = mrtRateM = 8 (2 - omega) / (8 - omega), i.e. the "magic" parameter
    // (1/omega - 1/2)(1/s_q - 1/2) = 3/16, so the bounce-back wall sits at the halfway point whatever the viscosity.
    // Follows omega when you change it at runtime. Only has an effect in collisionMode 3.
    bool  mrtMagic    = false;
    // Stability guard (see "positivity guard" in lbm_step.comp): |u| is capped at uLimit and nodes that would produce a negative
    // population are pulled toward equilibrium. limiterNodes = nodes corrected in the most recent sampled step, limiterPeak = max so far.
    // If limiterNodes stays > 0 for long the run is not resolved / too viscous-free: raise smagorinskyCs, add resolution or lower u_inlet.
    float uLimit        = 0.25f;
    // Cd / Cl / Cs are only reported once this many body lengths of flow have passed over the body (on top of the inlet ramp).
    // With uniformStart the whole tunnel is suddenly "hit" by the body: the start-up pressure wave and the impulsive-start force give
    // huge swings, including NEGATIVE Cd, for several flow-throughs. Wakes at high Re need ~10-20 body lengths to establish.
    double settleBodyLengths = 15.0;
    uint64_t SettleSteps() const
    {
        const double flow = (bodyLength > 0.0 && uInlet > 1e-6f) ? settleBodyLengths * bodyLength / (double)uInlet : 0.0;
        return (uint64_t)std::max(0, rampSteps) + (uint64_t)flow;
    }
    bool Settled() const { return stepCount >= SettleSteps(); }
    int   limiterNodes  = 0;
    int   limiterPeak   = 0;
    int   slipMask   = 0;       // free-slip domain walls: 1 floor, 2 ceiling, 4 side z=0, 8 side z=NZ-1 (0 = all no-slip)

    // force measurement
    double frontalArea     = 0.0;   // lattice cells^2 (set by SetBody, or override)
    double bodyLength      = 0.0;   // body extent along x in cells (set by SetBody) - used for Re
    double dEqVolume       = 0.0;   // diameter of the sphere with the same voxel count (set by SetBody), cells
    double dEqArea         = 0.0;   // diameter of the disc with the same frontal area (set by SetBody), cells
    int    bodyMin[3]      = { 0, 0, 0 }, bodyMax[3] = { -1, -1, -1 };   // body bounding box (nodes), set by SetBody
    int    probeX          = -1;    // x plane where the approach velocity is sampled (half a body length upstream)
    int    measureInterval = 5;     // measure on every n-th Step() call (read-back stalls the GPU briefly)
    int    avgWindowSteps  = 3000;  // Cd average / spread cover the last this-many lattice steps (not a cumulative mean)

    // set (and kept) by Step() when the force read-back shows a problem - main.cpp pauses on them
    bool   forceNonFinite  = false;   // some work group's body force was NaN/Inf  -> the field has diverged
    bool   forceTagMismatch = false;  // the force dispatch did not execute / the read-back was stale
    double gpuMsPerStep    = 0.0;     // smoothed GPU time per lattice step (GL timer query)
    std::string glErrorText;          // first OpenGL error seen around a measured step ("" = none)

    uint64_t stepCount = 0;
    GLuint   macroSSBO = 0;
    std::vector<ForceSample> history;

    bool   Ready() const { return prog != 0; }

    // inlet velocity currently applied (after the ramp)
    float CurrentInlet() const { return uInlet * RampFactor(stepCount); }

    // Smootherstep 0 -> 1: zero slope AND curvature at both ends. A linear ramp has a kink where it
    // ends, which launches an acoustic wave that rings in the tunnel for thousands of steps
    // and shows up as a slow oscillation in Cd / Cl.
    float RampFactor(uint64_t step) const
    {
        if (rampSteps <= 0) return 1.0f;
        const float x = std::min(1.0f, (float)step / (float)rampSteps);
        return x * x * x * (x * (6.0f * x - 15.0f) + 10.0f);
    }

    // ---- flow regime ----
    double Tau() const { return 1.0 / (double)omega; }
    double Nu()  const { return (Tau() - 0.5) / 3.0; }                       // lattice kinematic viscosity
    // Bulk viscosity of the MRT scheme (collisionMode 3), lattice units (BGK has nu_b = 2/3 nu).
    double BulkViscosityMRT() const { return (2.0 / 9.0) * (1.0 / (double)mrtRateBulk - 0.5); }
    static const char* CollisionName(int mode)
    {
        static const char* n[] = { "BGK", "BGK+Smagorinsky", "regularized+Smagorinsky", "MRT+Smagorinsky" };
        return (mode >= 0 && mode < 4) ? n[mode] : "?";
    }
    // NOTE: Re uses the molecular viscosity only; with collisionMode > 0 the local eddy viscosity adds to it
    // where the flow is under-resolved, so the effective Re is lower than this nominal value.
    double Re()  const { return bodyLength > 0 ? (double)uInlet * bodyLength / Nu() : NAN; }  // based on body length
    bool RampFinished() const { return stepCount >= (uint64_t)rampSteps; }

    // startVelocity: the velocity the grid was initialised with, i.e. the u_inlet value that was passed to
    // LBMGrid::Build() (0 = fluid started at rest). It seeds the inlet/outlet plane snapshots consistently.
    bool Init(const LBMGrid& grid, float u_inlet,
              const std::string& computePath = "shaders/lbm_step.comp",
              float startVelocity = 0.0f)
    {
        using namespace lbm_detail;
        Delete();

        if (!grid.flagSSBO || !grid.fSSBO) {
            std::cerr << "[LBMSolver] LBMGrid has not been built\n";
            return false;
        }
        prog = buildComputeProgram(computePath);
        if (!prog) return false;

        NX = grid.NX; NY = grid.NY; NZ = grid.NZ;
        flagBuf = grid.flagSSBO;
        fBuf    = grid.fSSBO;
        uInlet  = u_inlet;
        stepCount = 0;
        callCounter = 0;
        history.clear();

        const size_t nNodes = (size_t)NX * NY * NZ;
        // moments: solid nodes are never written by the solver, so start everything at (rho = 1, u = 0)
        macroSSBO = createSSBO(4, nNodes * 4 * sizeof(float));
        const float rest[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, macroSSBO);
        glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_RGBA32F, GL_RGBA, GL_FLOAT, rest);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        // inlet / outlet plane snapshots: [parity 2][plane 2][direction 19][y*... z*NY+y], initialised to the equilibrium
        // at rho = 1, u = (startVelocity, 0, 0) - the same state gridgen.comp wrote into the populations
        {
            static const float wts[19] = { 1.f/3, 1.f/18,1.f/18,1.f/18,1.f/18,1.f/18,1.f/18,
                                           1.f/36,1.f/36,1.f/36,1.f/36,1.f/36,1.f/36,1.f/36,1.f/36,1.f/36,1.f/36,1.f/36,1.f/36 };
            static const float cxs[19] = { 0, 1,-1, 0,0,0,0, 1,-1,1,-1, 1,-1,1,-1, 0,0,0,0 };
            const float u0 = startVelocity;
            const size_t nyz = (size_t)NY * NZ;
            std::vector<float> snap(2 * 2 * 19 * nyz);
            for (size_t blk = 0; blk < 4; ++blk)
                for (int s = 0; s < 19; ++s) {
                    const float cu = cxs[s] * u0;
                    const float feq = wts[s] * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * u0 * u0);
                    std::fill(snap.begin() + (blk * 19 + s) * nyz, snap.begin() + (blk * 19 + s + 1) * nyz, feq);
                }
            bcSSBO = createSSBO(3, snap.size() * sizeof(float), snap.data());
        }

        const int32_t zeros[8] = { 0, 0, 0, -1, 0, 0, 0, 0 };
        forceSSBO = createSSBO(6, sizeof(zeros), zeros);
        glGenQueries(1, &timerQuery);
        timerBusy = false;
        forceNonFinite = forceTagMismatch = false;
        limiterNodes = limiterPeak = 0;
        glErrorText.clear();
        gpuMsPerStep = 0.0;

        locNX = glGetUniformLocation(prog, "NX");
        locNY = glGetUniformLocation(prog, "NY");
        locNZ = glGetUniformLocation(prog, "NZ");
        locOmega  = glGetUniformLocation(prog, "omega");
        locUInlet = glGetUniformLocation(prog, "u_inlet");
        locCollision = glGetUniformLocation(prog, "collisionMode");
        locCs2       = glGetUniformLocation(prog, "smagCs2");
        locSpongeCells = glGetUniformLocation(prog, "spongeCells");
        locSpongeRate  = glGetUniformLocation(prog, "spongeRate");
        locMrtRates  = glGetUniformLocation(prog, "mrtRates");
        locMrtRateM  = glGetUniformLocation(prog, "mrtRateM");
        locULimit    = glGetUniformLocation(prog, "uLimit");
        locParity = glGetUniformLocation(prog, "parity");
        locWriteMacro = glGetUniformLocation(prog, "writeMacro");
        locForce  = glGetUniformLocation(prog, "computeForce");
        locTag    = glGetUniformLocation(prog, "stepTag");
        locSlip   = glGetUniformLocation(prog, "slipMask");

        std::cout << "[LBMSolver] ready (" << NX << "x" << NY << "x" << NZ
                  << ", omega = " << omega << ", u_inlet = " << uInlet << ")  in-place SoA solver, ~"
                  << (nNodes * (19 * 4 + 4 + 16)) / (1024 * 1024) << " MB on the GPU\n";
        return true;
    }

    // Frontal (projected on the y-z plane) area, length and fill ratio of the voxelised body.
    void SetBody(const VoxelResult& vox)
    {
        std::vector<uint8_t> col((size_t)vox.NY * vox.NZ, 0);
        int mn[3] = { 1 << 30, 1 << 30, 1 << 30 }, mx[3] = { -1, -1, -1 };
        size_t voxels = 0;
        for (int z = 0; z < vox.NZ; ++z)
            for (int y = 0; y < vox.NY; ++y)
                for (int x = 0; x < vox.NX; ++x)
                    if (vox.mask[((size_t)z * vox.NY + y) * vox.NX + x]) {
                        col[(size_t)z * vox.NY + y] = 1;
                        ++voxels;
                        mn[0] = std::min(mn[0], x); mx[0] = std::max(mx[0], x);
                        mn[1] = std::min(mn[1], y); mx[1] = std::max(mx[1], y);
                        mn[2] = std::min(mn[2], z); mx[2] = std::max(mx[2], z);
                    }
        size_t n = 0;
        for (uint8_t v : col) n += v;
        frontalArea = (double)n;
        if (voxels == 0) { bodyLength = 0.0; std::cout << "[LBMSolver] no body voxels found\n"; return; }

        bodyLength = (double)(mx[0] - mn[0] + 1);
        for (int k = 0; k < 3; ++k) { bodyMin[k] = mn[k]; bodyMax[k] = mx[k]; }
        probeX = std::max(2, mn[0] - std::max(4, (int)(0.5 * bodyLength)));
        const double bbox = bodyLength * (mx[1] - mn[1] + 1) * (mx[2] - mn[2] + 1);
        const double fill = (double)voxels / bbox;
        std::cout << "[LBMSolver] body: " << voxels << " voxels, " << bodyLength << " x "
                  << (mx[1] - mn[1] + 1) << " x " << (mx[2] - mn[2] + 1) << " cells, frontal area "
                  << n << " cells^2, fills " << (int)(100.0 * fill) << "% of its bounding box\n";
        // The voxelizer marks every voxel the surface touches, so the voxel body is a little larger than the mesh and
        // its bounding-box length, volume and frontal area do not agree. For a sphere the three diameters below should be
        // close; a spread above ~3% means Re (bbox length) and Cd (frontal area) are normalised with different sizes.
        const double kPi = 3.14159265358979323846;
        dEqVolume = std::cbrt(6.0 * (double)voxels / kPi);
        dEqArea   = std::sqrt(4.0 * frontalArea / kPi);
        std::cout << "[LBMSolver] equivalent diameters (cells): bbox " << bodyLength << ", volume " << dEqVolume
                  << ", frontal area " << dEqArea << "  (fill is expected in the mid 50s % for a sphere, not 52%)\n";
        const double blockage = frontalArea / ((double)std::max(1, NY - 2) * std::max(1, NZ - 2));
        std::cout << "[LBMSolver] blockage (frontal area / tunnel cross-section) = " << (int)(100.0 * blockage + 0.5) << "%\n";
        if (blockage > 0.05)
            std::cout << "[LBMSolver] WARNING: blockage above 5% - wall effects inflate Cd. Increase VoxelizeParams::side / above.\n";
        if (fill < 0.2)
            std::cout << "[LBMSolver] WARNING: the body looks hollow (a filled car normally fills 35-60% of its box).\n"
                         "            The mesh is probably not watertight - raise VoxelizeParams::closeRadius or carCells.\n";
    }

    // Advances the simulation by n lattice time steps.
    void Step(int n = 1)
    {
        if (!prog) return;

        // GPU time per step (non-blocking: harvest the previous query if it has finished)
        if (timerBusy) {
            GLint avail = 0;
            glGetQueryObjectiv(timerQuery, GL_QUERY_RESULT_AVAILABLE, &avail);
            if (avail) {
                GLuint64 ns = 0;
                glGetQueryObjectui64v(timerQuery, GL_QUERY_RESULT, &ns);
                const double ms = (double)ns * 1e-6 / std::max(1, timerSteps);
                gpuMsPerStep = gpuMsPerStep == 0.0 ? ms : 0.8 * gpuMsPerStep + 0.2 * ms;
                timerBusy = false;
            }
        }
        const bool timing = !timerBusy;
        if (timing) { glBeginQuery(GL_TIME_ELAPSED, timerQuery); timerSteps = n; }
        while (glGetError() != GL_NO_ERROR) {}                       // drop errors left by other code

        glUseProgram(prog);
        glUniform1i(locNX, NX);
        glUniform1i(locNY, NY);
        glUniform1i(locNZ, NZ);
        if (mrtMagic) mrtRateQ = mrtRateM = 8.0f * (2.0f - omega) / (8.0f - omega);
        glUniform1f(locOmega, omega);
        glUniform1i(locSlip, slipMask);
        glUniform1i(locCollision, collisionMode);
        glUniform1f(locCs2, smagorinskyCs * smagorinskyCs);
        glUniform1f(locULimit, uLimit);
        glUniform1i(locSpongeCells, std::max(0, std::min(spongeCells, NX / 4)));
        glUniform1f(locSpongeRate, std::min(0.5f, std::max(0.0f, spongeRate)));
        {
            auto clampRate = [](float s) { return std::min(1.999f, std::max(0.01f, s)); };
            glUniform4f(locMrtRates, clampRate(mrtRateBulk), clampRate(mrtRateEps), clampRate(mrtRateQ), clampRate(mrtRatePi));
            glUniform1f(locMrtRateM, clampRate(mrtRateM));
        }

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, flagBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, fBuf);          // populations, in place
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, bcSSBO);        // inlet/outlet plane snapshots
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, macroSSBO);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, forceSSBO);

        // work group is 32 x 4 x 2 (x-runs of 32 nodes -> coalesced access in the SoA layout)
        const GLuint gx = (GLuint)((NX + 31) / 32);
        const GLuint gy = (GLuint)((NY + 3) / 4);
        const GLuint gz = (GLuint)((NZ + 1) / 2);

        for (int s = 0; s < n; ++s) {
            const float uStep = uInlet * RampFactor(stepCount + 1);
            glUniform1f(locUInlet, uStep);

            bool measure = false;
            if (s == n - 1) { ++callCounter; measure = (callCounter % std::max(1, measureInterval)) == 0; }
            glUniform1i(locForce, measure ? 1 : 0);
            glUniform1i(locParity, (int)(stepCount & 1u));              // even: local step, odd: neighbour step
            glUniform1i(locWriteMacro, (s == n - 1) ? 1 : 0);           // moments are only needed once per Step() call
            glUniform1i(locTag, (int)(stepCount + 1));
            if (measure) {
                const int32_t init[8] = { 0, 0, 0, -1, 0, 0, 0, 0 };   // tag slot starts at -1 (= "dispatch did not run")
                glBindBuffer(GL_SHADER_STORAGE_BUFFER, forceSSBO);
                glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(init), init);
            }

            glDispatchCompute(gx, gy, gz);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

            if (measure) readForce(uStep);

            ++stepCount;
        }
        glUseProgram(0);
        if (timing) { glEndQuery(GL_TIME_ELAPSED); timerBusy = true; }
    }

    // ---- health check -----------------------------------------------------------
    // Reads the macro buffer back (about 16 bytes per node) and looks for divergence.
    // Call it every second or two, not every frame.
    struct Health {
        bool   ok = true;
        size_t nonFinite = 0;                 // nodes whose rho / u are NaN or Inf
        int    nonFiniteAt[3] = { -1, -1, -1 };
        double rhoMin = 1e30, rhoMax = -1e30, uMax = 0.0;
        double uProbe = 0.0;                  // mean ux over the body's frontal window at probeX
        int    rhoMaxAt[3] = { 0, 0, 0 }, uMaxAt[3] = { 0, 0, 0 };
        double mach() const { return uMax * 1.7320508; }     // Ma = u / c_s, c_s = 1/sqrt(3)
    };

    Health CheckHealth()
    {
        Health r;
        if (!prog || !macroSSBO || stepCount == 0) { r.rhoMin = r.rhoMax = 1.0; return r; }   // nothing simulated yet: report the rest state, not the +-1e30 search seeds
        const size_t nNodes = (size_t)NX * NY * NZ;
        macroCpu.resize(nNodes * 4);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, macroSSBO);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(nNodes * 4 * sizeof(float)), macroCpu.data());
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        for (size_t i = 0; i < nNodes; ++i) {
            const float* m = &macroCpu[i * 4];
            const int x = (int)(i % NX), y = (int)((i / NX) % NY), z = (int)(i / ((size_t)NX * NY));
            if (!std::isfinite(m[0]) || !std::isfinite(m[1]) || !std::isfinite(m[2]) || !std::isfinite(m[3])) {
                if (r.nonFinite++ == 0) { r.nonFiniteAt[0] = x; r.nonFiniteAt[1] = y; r.nonFiniteAt[2] = z; }
                continue;
            }
            r.rhoMin = std::min(r.rhoMin, (double)m[0]);
            if (m[0] > r.rhoMax) { r.rhoMax = m[0]; r.rhoMaxAt[0] = x; r.rhoMaxAt[1] = y; r.rhoMaxAt[2] = z; }
            const double u = std::sqrt((double)m[1] * m[1] + (double)m[2] * m[2] + (double)m[3] * m[3]);
            if (u > r.uMax) { r.uMax = u; r.uMaxAt[0] = x; r.uMaxAt[1] = y; r.uMaxAt[2] = z; }
        }
        r.ok = r.nonFinite == 0 && r.rhoMin > 0.3 && r.rhoMax < 3.0 && r.uMax < 0.6;

        if (probeX >= 0 && bodyMax[0] >= 0) {
            double sum = 0.0; size_t cnt = 0;
            for (int z = bodyMin[2]; z <= bodyMax[2]; ++z)
                for (int y = bodyMin[1]; y <= bodyMax[1]; ++y) {
                    const float ux = macroCpu[(((size_t)z * NY + y) * NX + probeX) * 4 + 1];
                    if (std::isfinite(ux)) { sum += ux; ++cnt; }
                }
            r.uProbe = cnt ? sum / (double)cnt : 0.0;
            lastUProbe = r.uProbe;
        }
        return r;
    }

    // ---- results -------------------------------------------------------------
    bool   HasCd()  const { return !history.empty() && std::isfinite(history.back().cd); }
    double Cd()     const { return history.empty() ? NAN : history.back().cd; }
    double Cl()     const { return history.empty() ? NAN : history.back().cl; }
    double Cs()     const { return history.empty() ? NAN : history.back().cs; }
    glm::dvec3 Force() const { return history.empty() ? glm::dvec3(0.0) : history.back().force; }

    // Approach velocity: mean ux over the body's frontal window, half a body length upstream.
    // Cd based on it is the fairer number when wall boundary layers speed up the core flow
    // (low Re, long tunnels). With the body present the probe sits in the body's own upstream
    // disturbance, so it reads a little low; the cleanest reference is an empty-tunnel run
    // (emptyTunnel in main.cpp).
    double ApproachVelocity() const { return lastUProbe; }
    double CdApproach() const
    {
        if (frontalArea <= 0.0 || lastUProbe <= 1e-6 || history.empty()) return NAN;
        return history.back().force.x / (0.5 * lastUProbe * lastUProbe * frontalArea);
    }

    // average over the last avgWindowSteps lattice steps (NAN until the ramp is over)
    double CdAvg() const { return average(&ForceSample::cd); }
    double ClAvg() const { return average(&ForceSample::cl); }
    double CsAvg() const { return average(&ForceSample::cs); }

    // relative spread (max-min)/mean of the Cd window: a rough "has it settled?" indicator
    double CdSpread() const
    {
        if (history.empty()) return NAN;
        const uint64_t last = history.back().step;
        const uint64_t from = last > (uint64_t)avgWindowSteps ? last - (uint64_t)avgWindowSteps : 0;
        double mn = 1e300, mx = -1e300, sum = 0.0; int cnt = 0;
        for (size_t k = history.size(); k-- > 0 && history[k].step >= from; ) {
            const double v = history[k].cd;
            if (!std::isfinite(v)) continue;
            mn = std::min(mn, v); mx = std::max(mx, v); sum += v; ++cnt;
        }
        return (cnt > 1 && sum != 0.0) ? (mx - mn) / (sum / cnt) : NAN;
    }

    // Relative change of the mean Cd between the last avgWindowSteps steps and the window before it.
    // Read Cd only once this is well below 1% (CdSpread alone cannot see a slow monotonic drift). NAN until 2 windows exist.
    double CdDrift() const
    {
        if (history.empty()) return NAN;
        const uint64_t last = history.back().step, W = (uint64_t)avgWindowSteps;
        if (last < 2 * W) return NAN;
        double s1 = 0.0, s0 = 0.0; int n1 = 0, n0 = 0;
        for (size_t k = history.size(); k-- > 0 && history[k].step + 2 * W >= last; ) {
            const double v = history[k].cd;
            if (!std::isfinite(v)) continue;
            if (history[k].step + W >= last) { s1 += v; ++n1; } else { s0 += v; ++n0; }
        }
        return (n0 && n1 && s0 != 0.0) ? (s1 / n1) / (s0 / n0) - 1.0 : NAN;
    }

    bool SaveHistory(const std::string& path) const
    {
        std::ofstream f(path);
        if (!f) return false;
        f << "step,Fx,Fy,Fz,Cd,Cl,Cs\n";
        for (const auto& s : history)
            f << s.step << ',' << s.force.x << ',' << s.force.y << ',' << s.force.z << ','
              << s.cd << ',' << s.cl << ',' << s.cs << '\n';
        return true;
    }

    // Frees the program and the solver-owned buffers. f / flag buffers belong to LBMGrid.
    void Delete()
    {
        if (prog)      glDeleteProgram(prog);
        if (macroSSBO) glDeleteBuffers(1, &macroSSBO);
        if (forceSSBO) glDeleteBuffers(1, &forceSSBO);
        if (bcSSBO)    glDeleteBuffers(1, &bcSSBO);
        if (timerQuery) { glDeleteQueries(1, &timerQuery); timerQuery = 0; }
        timerBusy = false;
        prog = 0; macroSSBO = 0; forceSSBO = 0; bcSSBO = 0;
        fBuf = flagBuf = 0;
        stepCount = 0;
    }

private:
    static constexpr double kForceScale = 1048576.0;    // 2^20, must match FORCE_SCALE in lbm_step.comp

    void readForce(float uStep)
    {
        int32_t acc[8] = { 0, 0, 0, -12345, 0, 0, 0, 0 };            // host-side sentinel too
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, forceSSBO);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(acc), acc);    // waits for the dispatch
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        const GLenum err = glGetError();
        if (err != GL_NO_ERROR && glErrorText.empty()) {
            glErrorText = "OpenGL error 0x" + std::to_string((unsigned)err) + " around step " + std::to_string(stepCount + 1);
            std::cerr << "[LBMSolver] " << glErrorText << "\n";
        }

        ForceSample s;
        s.step = stepCount + 1;
        const bool tagOk = acc[3] == (int32_t)(stepCount + 1);
        const bool bad   = acc[4] > 0;
        limiterNodes = acc[5];
        limiterPeak  = std::max(limiterPeak, limiterNodes);
        if (!tagOk) forceTagMismatch = true;
        if (bad)    forceNonFinite   = true;

        if (!tagOk || bad) {
            // never report a zero or a partial force for a broken sample: record NaN instead
            const double nan = std::numeric_limits<double>::quiet_NaN();
            s.force = glm::dvec3(nan);
        }
        else {
            s.force = glm::dvec3(acc[0], acc[1], acc[2]) / kForceScale;
            // coefficients only make sense once the inlet ramp is over AND the start-up transient has been flushed out
            if (frontalArea > 0.0 && uStep > 1e-6f && s.step >= SettleSteps()) {
                const double q = 0.5 * (double)uStep * uStep * frontalArea;      // 1/2 rho u^2 A, rho = 1
                s.cd = s.force.x / q;
                s.cl = s.force.y / q;
                s.cs = s.force.z / q;
            }
        }
        history.push_back(s);
        if (history.size() > 400000) history.erase(history.begin(), history.begin() + 100000);
    }

    // mean over the valid samples of the last avgWindowSteps lattice steps (NaN if there are none)
    double average(double ForceSample::* m) const
    {
        if (history.empty()) return NAN;
        const uint64_t last = history.back().step;
        const uint64_t from = last > (uint64_t)avgWindowSteps ? last - (uint64_t)avgWindowSteps : 0;
        double sum = 0.0; int cnt = 0;
        for (size_t k = history.size(); k-- > 0 && history[k].step >= from; ) {
            const double v = history[k].*m;
            if (!std::isfinite(v)) continue;
            sum += v; ++cnt;
        }
        return cnt ? sum / cnt : NAN;
    }

    std::vector<float> macroCpu;
    double lastUProbe = 0.0;
    GLuint prog = 0, forceSSBO = 0;
    GLuint fBuf = 0, flagBuf = 0, bcSSBO = 0;
    int NX = 0, NY = 0, NZ = 0;
    uint64_t callCounter = 0;
    GLint locNX = -1, locNY = -1, locNZ = -1, locOmega = -1, locUInlet = -1,
          locCollision = -1, locCs2 = -1, locMrtRates = -1, locMrtRateM = -1, locULimit = -1, locSpongeCells = -1, locSpongeRate = -1, locParity = -1, locWriteMacro = -1, locForce = -1, locTag = -1, locSlip = -1;
    GLuint timerQuery = 0;
    bool   timerBusy = false;
    int    timerSteps = 0;
};
