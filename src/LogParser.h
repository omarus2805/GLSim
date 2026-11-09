// ---------------------------------------------------------------------------
// LogParser.h  -  turns the console lines printed by SimGL into numbers the launcher can show.
// The formats match the std::printf calls in main.cpp ([Cd], [sim], [ref], [health], [limiter], [gpu], [approach], [SIM], ...).
// ---------------------------------------------------------------------------
#pragma once

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace logparse {

struct Live
{
    // [Cd] / [sim]
    bool   hasCd = false;
    unsigned long long step = 0;
    double Re = 0, tau = 0, Cd = NAN, CdAvg = NAN, spread = NAN, Cl = NAN, Cs = NAN, Fx = NAN, Fy = NAN, Fz = NAN;
    // settling
    bool settling = false; unsigned long long settleStep = 0, settleTotal = 0;
    // [ref]
    bool hasRef = false; double refCd = 0, refErrPct = NAN, drift = NAN, refSpread = NAN; bool converged = false;
    // [limiter]
    bool hasLimiter = false; int limiterNodes = 0, limiterPeak = 0;
    // [health]
    bool hasHealth = false; double rhoMin = 0, rhoMax = 0, uMax = 0, mach = 0; unsigned long long nonFinite = 0;
    // [gpu]
    bool hasGpu = false; double msPerStep = 0, mlups = 0;
    // [approach]
    bool hasApproach = false; double uProbe = 0, uProbeRatio = 0;
    // alerts
    bool diverged = false; bool stopped = false;
    std::string lastAlert;
    // one-off reports
    std::vector<std::string> setup;      // [preset] [config] [LBMSolver] body / equivalent diameters, [Voxelizer], [GPUVoxelizer], [LBMGrid]
};

struct HistoryPoint { double step, cd, cdAvg; };

// returns true if the line was recognised
inline bool parseLine(const std::string& line, Live& L, std::vector<HistoryPoint>* hist)
{
    const char* s = line.c_str();
    unsigned long long u1 = 0, u2 = 0;
    double a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0, h = 0, i = 0, j = 0;
    int n1 = 0, n2 = 0;

    if (line.rfind("[Cd] step", 0) == 0) {
        if (std::sscanf(s, "[Cd] step %llu Re = %lf (tau %lf) Cd = %lf (avg %lf, spread %lf%%) Cl = %lf Cs = %lf F = (%lf, %lf, %lf)",
                        &u1, &a, &b, &c, &d, &e, &f, &g, &h, &i, &j) >= 5) {
            L.hasCd = true; L.step = u1; L.Re = a; L.tau = b; L.Cd = c; L.CdAvg = d; L.spread = e / 100.0;
            L.Cl = f; L.Cs = g; L.Fx = h; L.Fy = i; L.Fz = j; L.settling = false;
            if (hist) hist->push_back({ (double)u1, c, d });
            return true;
        }
        return false;
    }
    if (line.rfind("[Cd] settling", 0) == 0) {
        if (std::sscanf(s, "[Cd] settling: step %llu of %llu", &u1, &u2) == 2) { L.settling = true; L.settleStep = u1; L.settleTotal = u2; return true; }
        return false;
    }
    if (line.rfind("[Cd] WARNING", 0) == 0) { L.lastAlert = line; return true; }
    if (line.rfind("[sim] step", 0) == 0) {
        if (std::sscanf(s, "[sim] step %llu Re = %lf (tau %lf) inlet u = %lf", &u1, &a, &b, &c) >= 3) { L.step = u1; L.Re = a; L.tau = b; return true; }
        return false;
    }
    if (line.rfind("[ref]", 0) == 0) {
        const int cnt = std::sscanf(s, "[ref] Cd(avg) %lf vs reference %lf: %lf%% window drift %lf%%, spread %lf%%", &a, &b, &c, &d, &e);
        if (cnt >= 3) {
            L.hasRef = true; L.refCd = b; L.refErrPct = c;
            L.drift = cnt >= 4 ? d / 100.0 : NAN; L.refSpread = cnt >= 5 ? e / 100.0 : NAN;
            L.converged = line.find("NOT converged") == std::string::npos && line.find("converged") != std::string::npos;
            return true;
        }
        return false;
    }
    if (line.rfind("[limiter]", 0) == 0) {
        if (std::sscanf(s, "[limiter] %d nodes needed the positivity / |u| guard at the last sample (peak %d)", &n1, &n2) == 2) {
            L.hasLimiter = true; L.limiterNodes = n1; L.limiterPeak = n2; return true;
        }
        return false;
    }
    if (line.rfind("[health]", 0) == 0) {
        if (std::sscanf(s, "[health] rho [%lf, %lf] (max at %*d,%*d,%*d) max|u| = %lf (Ma %lf) at %*d,%*d,%*d non-finite nodes: %llu", &a, &b, &c, &d, &u1) >= 4) {
            L.hasHealth = true; L.rhoMin = a; L.rhoMax = b; L.uMax = c; L.mach = d; L.nonFinite = u1; return true;
        }
        // the STOP variant has two spaces and no 'max at' part
        if (std::sscanf(s, "[health] rho [%lf, %lf] max|u| = %lf (Ma %lf)", &a, &b, &c, &d) >= 4) {
            L.hasHealth = true; L.rhoMin = a; L.rhoMax = b; L.uMax = c; L.mach = d; return true;
        }
        return false;
    }
    if (line.rfind("[gpu]", 0) == 0) {
        if (std::sscanf(s, "[gpu] %lf ms per lattice step (%lf MLUPS)", &a, &b) == 2) { L.hasGpu = true; L.msPerStep = a; L.mlups = b; return true; }
        return false;
    }
    if (line.rfind("[approach]", 0) == 0) {
        if (std::sscanf(s, "[approach] u at x = %*d (upstream of the body) = %lf = %lf x u_inlet", &a, &b) == 2) { L.hasApproach = true; L.uProbe = a; L.uProbeRatio = b; return true; }
        return false;
    }
    if (line.rfind("[SIM]", 0) == 0) {
        L.lastAlert = line;
        if (line.find("DIVERGED") != std::string::npos) L.diverged = true;
        if (line.find("STOP") != std::string::npos)     L.stopped = true;
        return true;
    }
    static const char* kSetupTags[] = { "[preset]", "[config]", "[LBMSolver]", "[Voxelizer]", "[GPUVoxelizer]", "[LBMGrid]" };
    for (const char* t : kSetupTags)
        if (line.rfind(t, 0) == 0) { if (L.setup.size() < 40) L.setup.push_back(line); return true; }
    return false;
}

} // namespace logparse
