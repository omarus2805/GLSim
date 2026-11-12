// ---------------------------------------------------------------------------
// launcher_main.cpp  -  "SimLauncher": pick a preset + model, tweak the settings, run SimGL, read its results.
//
//   Setup tab   : presets (built-in + your own), model picker, domain / flow / collision / clean-up / measurement settings
//                 with live checks (Re, tau, Mach, node count, VRAM, warnings).
//   Results tab : everything SimGL prints to its console, parsed into live values, a Cd plot and the full log.
//   Run         : writes runs/<time>_<preset>/config.ini, starts SimGL with --config, keeps log.txt next to it.
//
//   Models folder: by default <launcher folder>/models. Change it in the Model section (type a path or use Browse...),
//                  or start the launcher with  --models <folder>. The choice is remembered in launcher.ini next to
//                  the launcher executable (nothing is stored while the default is in use).
// ---------------------------------------------------------------------------
#include <glad/glad.h>
#include <imgui.h>
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include <GLFW/glfw3.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "SimConfig.h"
#include "LogParser.h"
#include "ProcessRunner.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shobjidl.h>
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "shell32.lib")
#endif

using simcfg::SimConfig;
namespace fs = std::filesystem;

// ------------------------------------------------------------------ app state
struct App
{
    fs::path root, exeDir, simExe, presetDir, runsDir;
    fs::path modelsDir, settingsFile;                 // models folder (default: <exeDir>/models) and launcher.ini
    char     modelsDirBuf[1024] = "";                 // text box contents for the models folder

    std::vector<SimConfig> presets;
    std::vector<fs::path>  presetPaths;
    int       presetIdx = -1;
    SimConfig cfg, loadedCfg;
    std::vector<std::string> models;                  // model files found under modelsDir, relative to modelsDir
    char   newName[128] = "my preset";
    double targetRe = 20.0;

    std::string status;
    ImVec4      statusColor = ImVec4(0.8f, 0.8f, 0.8f, 1.0f);

    procrun::ProcessRunner proc;
    bool          runActive = false;
    fs::path      runDir;
    std::ofstream logFile;
    std::deque<std::string> log;
    logparse::Live live;
    std::vector<logparse::HistoryPoint> hist;
    std::string viewingRun;                       // name of the run shown in the Results tab (empty = none yet)

    std::vector<std::string> pastRuns;
    int  pastIdx = -1;
    bool gotoResults = false;
    bool autoScroll = true;
    bool confirmDelete = false;
    ImGuiTextFilter filter;
};

static void setStatus(App& a, const std::string& s, bool error = false)
{
    a.status = s;
    a.statusColor = error ? ImVec4(1.0f, 0.45f, 0.4f, 1.0f) : ImVec4(0.55f, 0.9f, 0.55f, 1.0f);
}

// ------------------------------------------------------------------ files
static fs::path findRoot(const fs::path& start)
{
    // The project root is the folder that holds "shaders". The models folder is configurable now, so it is not required here.
    fs::path d = start;
    for (int i = 0; i < 7 && !d.empty(); ++i) {
        std::error_code ec;
        if (fs::exists(d / "shaders", ec)) return d;
        if (!d.has_parent_path() || d.parent_path() == d) break;
        d = d.parent_path();
    }
    std::error_code ec;
    fs::path cwd = fs::current_path(ec);
    for (int i = 0; i < 4 && !cwd.empty(); ++i) {
        if (fs::exists(cwd / "shaders", ec)) return cwd;
        if (cwd.parent_path() == cwd) break;
        cwd = cwd.parent_path();
    }
    return start;
}

// ---- models folder ------------------------------------------------------
// Default: "models" next to the launcher executable. If that does not exist but the project root has one, use that instead.
static fs::path defaultModelsDir(const App& a)
{
    std::error_code ec;
    const fs::path next = a.exeDir / "models";
    if (!fs::exists(next, ec) && fs::exists(a.root / "models", ec)) return a.root / "models";
    return next;
}

// Text typed or pasted by the user -> clean absolute folder path (relative paths are taken relative to the launcher folder).
static fs::path normalizeDir(const App& a, std::string text)
{
    text = simcfg::trim(text);
    if (text.size() >= 2 && text.front() == '"' && text.back() == '"') text = simcfg::trim(text.substr(1, text.size() - 2));
    if (text.empty()) return fs::path();
    fs::path p(text);
    if (p.is_relative()) p = a.exeDir / p;
    p = p.lexically_normal();
    if (!p.has_filename() && p.has_parent_path()) p = p.parent_path();     // drop a trailing slash
    return p;
}

static std::string readSetting(const fs::path& file, const std::string& key)
{
    std::ifstream f(file);
    std::string line;
    while (f && std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        if (simcfg::trim(line.substr(0, eq)) == key) return simcfg::trim(line.substr(eq + 1));
    }
    return std::string();
}

static void persistModelsDir(App& a)
{
    std::error_code ec;
    if (a.modelsDir.lexically_normal() == defaultModelsDir(a).lexically_normal()) {   // default in use: keep no setting
        fs::remove(a.settingsFile, ec);
        return;
    }
    std::ofstream f(a.settingsFile, std::ios::trunc);
    if (f) f << "models_dir=" << a.modelsDir.generic_string() << '\n';
}

static void scanModels(App& a)
{
    static const std::set<std::string> ext = { ".fbx", ".obj", ".gltf", ".glb", ".dae", ".stl", ".ply", ".3ds", ".blend" };
    a.models.clear();
    std::error_code ec;
    const fs::path dir = a.modelsDir;
    if (dir.empty() || !fs::is_directory(dir, ec)) return;
    for (fs::recursive_directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end; it != end; it.increment(ec)) {
        if (ec) break;
        if (!it->is_regular_file(ec)) continue;
        std::string e = it->path().extension().string();
        std::transform(e.begin(), e.end(), e.begin(), [](unsigned char ch) { return (char)std::tolower(ch); });
        if (ext.count(e)) a.models.push_back(fs::relative(it->path(), dir, ec).generic_string());
    }
    std::sort(a.models.begin(), a.models.end());
}

// Sets the models folder (empty path = default), refreshes the model list and optionally remembers the choice.
static void setModelsDir(App& a, const fs::path& dir, bool persist)
{
    a.modelsDir = dir.empty() ? defaultModelsDir(a) : dir;
    std::snprintf(a.modelsDirBuf, sizeof(a.modelsDirBuf), "%s", a.modelsDir.string().c_str());
    scanModels(a);
    if (persist) persistModelsDir(a);
}

static void reportModelsDir(App& a)
{
    std::error_code ec;
    if (!fs::is_directory(a.modelsDir, ec)) setStatus(a, "models folder does not exist: " + a.modelsDir.string(), true);
    else setStatus(a, "models folder: " + a.modelsDir.string() + "  (" + std::to_string(a.models.size()) + " model file(s))");
}

// Where a model setting really points to. Absolute paths are used as they are; relative ones are looked up in the models
// folder, then in the project root (old presets say "models/car.fbx"), then by bare file name in the models folder.
static fs::path resolveModel(const App& a, const std::string& model)
{
    std::error_code ec;
    const fs::path m(model);
    if (m.empty()) return fs::path();
    if (m.is_absolute()) return m;
    const fs::path cands[] = { a.modelsDir / m, a.root / m, a.modelsDir / m.filename() };
    for (const auto& c : cands) if (fs::exists(c, ec)) return c;
    return a.modelsDir / m;
}

#ifdef _WIN32
// Native "pick a folder" dialog.
static bool browseForFolder(const fs::path& initial, fs::path& out)
{
    bool ok = false;
    const HRESULT hrInit = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    IFileOpenDialog* dlg = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_ALL, IID_PPV_ARGS(&dlg)))) {
        DWORD opts = 0;
        dlg->GetOptions(&opts);
        dlg->SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
        dlg->SetTitle(L"Select the models folder");
        std::error_code ec;
        if (!initial.empty() && fs::is_directory(initial, ec)) {
            IShellItem* init = nullptr;
            if (SUCCEEDED(SHCreateItemFromParsingName(initial.c_str(), nullptr, IID_PPV_ARGS(&init)))) { dlg->SetFolder(init); init->Release(); }
        }
        if (SUCCEEDED(dlg->Show(GetActiveWindow()))) {
            IShellItem* item = nullptr;
            if (SUCCEEDED(dlg->GetResult(&item))) {
                PWSTR p = nullptr;
                if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &p))) { out = fs::path(p); CoTaskMemFree(p); ok = true; }
                item->Release();
            }
        }
        dlg->Release();
    }
    if (SUCCEEDED(hrInit)) CoUninitialize();
    return ok;
}
#endif

static void selectPreset(App& a, int i)
{
    if (i < 0 || i >= (int)a.presets.size()) return;
    a.presetIdx = i;
    a.cfg = a.presets[i];
    a.loadedCfg = a.cfg;
    a.targetRe = a.cfg.Re();
}

static void loadPresets(App& a, const std::string& keepName = "")
{
    std::error_code ec;
    fs::create_directories(a.presetDir, ec);
    const auto builtins = simcfg::builtinPresets();
    for (const auto& b : builtins) {                      // first start (or deleted file): write the shipped presets
        const fs::path p = a.presetDir / (simcfg::sanitizeFileName(b.name) + ".preset");
        if (!fs::exists(p, ec)) b.save(p);
    }
    std::vector<std::pair<SimConfig, fs::path>> all;
    for (const auto& e : fs::directory_iterator(a.presetDir, ec)) {
        if (!e.is_regular_file() || e.path().extension() != ".preset") continue;
        SimConfig c;
        if (SimConfig::load(e.path(), c)) all.push_back({ c, e.path() });
    }
    auto order = [&](const SimConfig& c) {
        for (size_t i = 0; i < builtins.size(); ++i) if (builtins[i].name == c.name) return (int)i;
        return 1000;
        };
    std::sort(all.begin(), all.end(), [&](const auto& x, const auto& y) {
        const int ox = order(x.first), oy = order(y.first);
        return ox != oy ? ox < oy : x.first.name < y.first.name;
        });
    a.presets.clear(); a.presetPaths.clear();
    for (auto& p : all) { a.presets.push_back(p.first); a.presetPaths.push_back(p.second); }
    int pick = -1;
    for (int i = 0; i < (int)a.presets.size(); ++i) if (a.presets[i].name == keepName) pick = i;
    if (pick < 0) for (int i = 0; i < (int)a.presets.size(); ++i) if (a.presets[i].name == "sphere Re~20") pick = i;
    if (pick < 0 && !a.presets.empty()) pick = 0;
    selectPreset(a, pick);
}

static void scanRuns(App& a)
{
    a.pastRuns.clear();
    std::error_code ec;
    if (!fs::exists(a.runsDir, ec)) return;
    for (const auto& e : fs::directory_iterator(a.runsDir, ec))
        if (e.is_directory() && fs::exists(e.path() / "log.txt", ec)) a.pastRuns.push_back(e.path().filename().string());
    std::sort(a.pastRuns.rbegin(), a.pastRuns.rend());     // newest first
}

// ------------------------------------------------------------------ log handling
static void addLogLine(App& a, const std::string& line, bool toFile)
{
    a.log.push_back(line);
    if (a.log.size() > 30000) a.log.pop_front();
    if (toFile && a.logFile.is_open()) { a.logFile << line << '\n'; a.logFile.flush(); }
    logparse::parseLine(line, a.live, &a.hist);
}

static void clearResults(App& a)
{
    a.log.clear(); a.live = logparse::Live(); a.hist.clear();
}

static void loadPastRun(App& a, const std::string& name)
{
    std::ifstream f(a.runsDir / name / "log.txt");
    if (!f) { setStatus(a, "cannot read that log", true); return; }
    clearResults(a);
    std::string line;
    while (std::getline(f, line)) { if (!line.empty() && line.back() == '\r') line.pop_back(); addLogLine(a, line, false); }
    a.viewingRun = name;
}

static bool startRun(App& a)
{
    if (a.proc.running()) { setStatus(a, "a simulation is already running", true); return false; }
    const SimConfig& c = a.cfg;
    std::error_code ec;
    const fs::path mp = resolveModel(a, c.model);
    if (mp.empty() || !fs::exists(mp, ec)) { setStatus(a, "model not found: " + mp.string() + "  (models folder: " + a.modelsDir.string() + ")", true); return false; }
    if (!fs::exists(a.simExe, ec)) { setStatus(a, "SimGL executable not found next to the launcher: " + a.simExe.string(), true); return false; }
    const fs::path shaders = a.root / "shaders";
    if (!fs::exists(shaders, ec)) { setStatus(a, "shaders folder not found: " + shaders.string(), true); return false; }

    char stamp[32];
    const std::time_t t = std::time(nullptr);
    std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&t));
    const std::string runName = std::string(stamp) + "_" + simcfg::sanitizeFileName(c.name);
    a.runDir = a.runsDir / runName;
    fs::create_directories(a.runDir, ec);

    // SimGL gets the full path of the model, so it does not matter where the models folder is.
    SimConfig runCfg = c;
    runCfg.model = mp.generic_string();
    if (!runCfg.save(a.runDir / "config.ini")) { setStatus(a, "cannot write " + (a.runDir / "config.ini").string(), true); return false; }

    clearResults(a);
    a.logFile.close();
    a.logFile.open(a.runDir / "log.txt", std::ios::binary);
    a.viewingRun = runName;

    std::string err;
    const std::vector<std::string> args = { "--config", (a.runDir / "config.ini").string(), "--root", a.root.string(), "--out", a.runDir.string() };
    if (!a.proc.start(a.simExe.string(), args, a.root.string(), err)) { setStatus(a, err, true); return false; }
    a.runActive = true;
    a.gotoResults = true;
    addLogLine(a, "[launcher] started " + a.simExe.filename().string() + " with preset \"" + c.name + "\"  (run folder: " + a.runDir.string() + ")", true);
    addLogLine(a, "[launcher] model: " + mp.string(), true);
    setStatus(a, "running: " + c.name);
    return true;
}

static void pumpProcess(App& a)
{
    std::vector<std::string> lines;
    a.proc.poll(lines);
    for (auto& l : lines) addLogLine(a, l, true);
    if (a.runActive && a.proc.finished()) {
        a.runActive = false;
        addLogLine(a, "[launcher] SimGL exited with code " + std::to_string(a.proc.exitCode()), true);
        a.logFile.close();
        scanRuns(a);
        setStatus(a, a.proc.exitCode() == 0 ? "finished" : "SimGL exited with code " + std::to_string(a.proc.exitCode()), a.proc.exitCode() != 0);
    }
}

// ------------------------------------------------------------------ small widgets
static void warn(const char* text, bool severe) { ImGui::TextColored(severe ? ImVec4(1.0f, 0.45f, 0.4f, 1.0f) : ImVec4(1.0f, 0.85f, 0.35f, 1.0f), "%s %s", severe ? "[!]" : "[i]", text); }

static bool slipBit(SimConfig& c, const char* label, int mask)
{
    bool b = (c.slipMask & mask) != 0;
    if (ImGui::Checkbox(label, &b)) { c.slipMask = b ? (c.slipMask | mask) : (c.slipMask & ~mask); return true; }
    return false;
}

static void drawCdPlot(const std::vector<logparse::HistoryPoint>& h, double ref, ImVec2 size)
{
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 p0 = ImGui::GetCursorScreenPos(), p1(p0.x + size.x, p0.y + size.y);
    dl->AddRectFilled(p0, p1, IM_COL32(18, 22, 26, 255));
    dl->AddRect(p0, p1, IM_COL32(90, 90, 90, 255));
    ImGui::Dummy(size);
    if (h.size() < 2) { dl->AddText(ImVec2(p0.x + 8, p0.y + 6), IM_COL32(160, 160, 160, 255), "waiting for Cd samples (they start after the settling phase)..."); return; }
    double ymin = 1e300, ymax = -1e300, xmin = h.front().step, xmax = h.back().step;
    for (const auto& q : h) for (double v : { q.cd, q.cdAvg }) if (std::isfinite(v)) { ymin = std::min(ymin, v); ymax = std::max(ymax, v); }
    if (ref > 0.0) { ymin = std::min(ymin, ref); ymax = std::max(ymax, ref); }
    if (!(ymax > ymin)) { ymin -= 0.5; ymax += 0.5; }
    const double pad = 0.1 * (ymax - ymin); ymin -= pad; ymax += pad;
    if (xmax <= xmin) xmax = xmin + 1.0;
    auto sx = [&](double x) { return p0.x + 6 + (float)((x - xmin) / (xmax - xmin)) * (size.x - 12); };
    auto sy = [&](double y) { return p1.y - 6 - (float)((y - ymin) / (ymax - ymin)) * (size.y - 12); };
    if (ref > 0.0) dl->AddLine(ImVec2(p0.x + 2, sy(ref)), ImVec2(p1.x - 2, sy(ref)), IM_COL32(90, 200, 90, 200), 1.5f);
    for (int pass = 0; pass < 2; ++pass) {
        const ImU32 col = pass == 0 ? IM_COL32(140, 140, 140, 200) : IM_COL32(80, 200, 255, 255);
        bool have = false; ImVec2 prev;
        for (const auto& q : h) {
            const double v = pass == 0 ? q.cd : q.cdAvg;
            if (!std::isfinite(v)) { have = false; continue; }
            const ImVec2 cur(sx(q.step), sy(v));
            if (have) dl->AddLine(prev, cur, col, pass == 0 ? 1.0f : 2.0f);
            prev = cur; have = true;
        }
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.3f", ymax); dl->AddText(ImVec2(p0.x + 8, p0.y + 4), IM_COL32(170, 170, 170, 255), buf);
    std::snprintf(buf, sizeof(buf), "%.3f", ymin); dl->AddText(ImVec2(p0.x + 8, p1.y - ImGui::GetTextLineHeight() - 4), IM_COL32(170, 170, 170, 255), buf);
    std::snprintf(buf, sizeof(buf), "step %.0f", xmax); dl->AddText(ImVec2(p1.x - 90, p1.y - ImGui::GetTextLineHeight() - 4), IM_COL32(170, 170, 170, 255), buf);
    dl->AddText(ImVec2(p1.x - 250, p0.y + 4), IM_COL32(140, 140, 140, 255), "Cd");
    dl->AddText(ImVec2(p1.x - 220, p0.y + 4), IM_COL32(80, 200, 255, 255), "Cd (window avg)");
    if (ref > 0.0) dl->AddText(ImVec2(p1.x - 100, p0.y + 4), IM_COL32(90, 200, 90, 255), "reference");
}

// ------------------------------------------------------------------ Setup tab
static void drawSetup(App& a)
{
    SimConfig& c = a.cfg;
    const bool modified = c.toText() != a.loadedCfg.toText();

    // ---------------- presets
    ImGui::SeparatorText("Preset");
    {
        std::string label = a.presetIdx >= 0 ? a.presets[a.presetIdx].name : "(none)";
        if (modified) label += "   (modified)";
        ImGui::SetNextItemWidth(360);
        if (ImGui::BeginCombo("##preset", label.c_str())) {
            for (int i = 0; i < (int)a.presets.size(); ++i) {
                const std::string item = a.presets[i].name + (a.presets[i].builtin ? "   [built-in]" : "");
                if (ImGui::Selectable(item.c_str(), i == a.presetIdx)) selectPreset(a, i);
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (ImGui::Button("Reload from disk")) { loadPresets(a, a.presetIdx >= 0 ? a.presets[a.presetIdx].name : ""); setStatus(a, "presets reloaded"); }

        const bool canOverwrite = a.presetIdx >= 0 && !a.presets[a.presetIdx].builtin;
        ImGui::BeginDisabled(!canOverwrite || !modified);
        if (ImGui::Button("Save")) {
            c.name = a.presets[a.presetIdx].name; c.builtin = false;
            if (c.save(a.presetPaths[a.presetIdx])) { loadPresets(a, c.name); setStatus(a, "saved " + c.name); }
            else setStatus(a, "could not write the preset file", true);
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(!canOverwrite);
        if (ImGui::Button("Delete")) a.confirmDelete = true;
        ImGui::EndDisabled();
        if (!canOverwrite) { ImGui::SameLine(); ImGui::TextDisabled("(built-in presets are read-only: change anything and use \"Save as new\")"); }

        ImGui::SetNextItemWidth(260);
        ImGui::InputText("##newname", a.newName, sizeof(a.newName));
        ImGui::SameLine();
        if (ImGui::Button("Save as new preset")) {
            const std::string nm = simcfg::trim(a.newName);
            if (nm.empty()) setStatus(a, "give the preset a name first", true);
            else {
                const fs::path p = a.presetDir / (simcfg::sanitizeFileName(nm) + ".preset");
                std::error_code ec;
                if (fs::exists(p, ec)) setStatus(a, "a preset with that file name already exists - pick another name", true);
                else {
                    SimConfig n = c; n.name = nm; n.builtin = false;
                    if (n.save(p)) { loadPresets(a, nm); setStatus(a, "created preset \"" + nm + "\""); }
                    else setStatus(a, "could not write " + p.string(), true);
                }
            }
        }
    }
    if (a.confirmDelete) { ImGui::OpenPopup("Delete preset?"); a.confirmDelete = false; }
    if (ImGui::BeginPopupModal("Delete preset?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::Text("Delete \"%s\"? The file is removed from the presets folder.", a.presetIdx >= 0 ? a.presets[a.presetIdx].name.c_str() : "");
        if (ImGui::Button("Delete", ImVec2(120, 0))) {
            std::error_code ec;
            if (a.presetIdx >= 0) fs::remove(a.presetPaths[a.presetIdx], ec);
            loadPresets(a);
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(120, 0))) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    // ---------------- summary + checks
    ImGui::SeparatorText("Summary and checks");
    {
        const auto e = c.estimate();
        ImGui::Text("Re = %.1f   (based on %.0f cells)    tau = %.4f   nu = %.5f    Mach = %.3f", c.Re(), c.bodyCells(), c.tau(), c.nu(), c.Mach());
        ImGui::Text("Grid ~ %lld x %lld x %lld = %.2f M nodes  (~%.2f GB of GPU memory)%s", e.NX, e.NY, e.NZ, e.nodes / 1e6, e.gbytes,
            e.coarsened ? "   -> will be coarsened" : "");
        ImGui::Text("Cd is reported from step %d  (inlet ramp %d + settle %d)", (c.uniformStart ? 0 : c.rampSteps) + c.settleSteps, c.uniformStart ? 0 : c.rampSteps, c.settleSteps);
        std::error_code ec;
        const fs::path mp = resolveModel(a, c.model);
        if (mp.empty() || !fs::exists(mp, ec)) warn("model file not found - pick one in the Model section (or fix the models folder)", true);
        if (c.collision == 0 && c.omega > 1.9f) warn("plain BGK this close to omega = 2 diverges; use a regularized or MRT collision", true);
        else if (c.omega > 1.97f) warn("omega above 1.97: very low viscosity, expect the [limiter] line to be active (raise Cs or the resolution)", false);
        if (c.Mach() > 0.15) warn("Mach number above 0.15: compressibility errors grow, lower u_inlet", false);
        if (e.coarsened) { char b[160]; std::snprintf(b, sizeof(b), "the grid exceeds the VRAM budget and will be coarsened to ~%.1f cells across the body", e.cells); warn(b, false); }
        if ((c.slipMask & 1) && std::abs(c.groundGap - c.above * c.carCells) > 1.5f) warn("floor is free-slip but the floor gap differs from 'above' x cells: a body meant to sit centred will be off-centre", false);
        if (c.mrtMagic && c.collision != 3) warn("'magic' MRT rates only apply in the MRT collision mode", false);
        if (c.emptyTunnel) warn("empty tunnel: Cd is meaningless, only the [approach] velocity is useful", false);
    }

    // ---------------- model
    ImGui::SeparatorText("Model");
    {
        // ---- models folder (type a path, press Enter or click away; Browse... opens a folder dialog on Windows)
        ImGui::SetNextItemWidth(460);
        ImGui::InputText("Models folder", a.modelsDirBuf, sizeof(a.modelsDirBuf));
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            setModelsDir(a, normalizeDir(a, a.modelsDirBuf), true);     // empty text = back to the default
            reportModelsDir(a);
        }
#ifdef _WIN32
        ImGui::SameLine();
        if (ImGui::Button("Browse...")) {
            fs::path picked;
            if (browseForFolder(a.modelsDir, picked)) { setModelsDir(a, picked, true); reportModelsDir(a); }
        }
#endif
        ImGui::SameLine();
        if (ImGui::Button("Default")) { setModelsDir(a, fs::path(), true); reportModelsDir(a); }
        {
            std::error_code ec;
            if (!fs::is_directory(a.modelsDir, ec)) warn("this folder does not exist", true);
        }

        // ---- model file inside that folder
        const fs::path resolved = resolveModel(a, c.model);
        std::string curRel = c.model;                           // what the combo compares against
        {
            const fs::path rel = resolved.lexically_relative(a.modelsDir);
            if (!rel.empty() && rel.begin()->string() != "..") curRel = rel.generic_string();
        }
        int cur = -1;
        for (int i = 0; i < (int)a.models.size(); ++i) if (a.models[i] == curRel) cur = i;
        const std::string label = cur >= 0 ? a.models[cur] : (c.model + "   (not in the models folder)");
        ImGui::SetNextItemWidth(460);
        if (ImGui::BeginCombo("Model file", label.c_str())) {
            for (int i = 0; i < (int)a.models.size(); ++i) if (ImGui::Selectable(a.models[i].c_str(), i == cur)) c.model = a.models[i];
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (ImGui::Button("Rescan")) { scanModels(a); reportModelsDir(a); }
        if (a.models.empty()) ImGui::TextDisabled("no model files found under %s", a.modelsDir.string().c_str());
        float r[3] = { c.rotX, c.rotY, c.rotZ };
        ImGui::SetNextItemWidth(360);
        if (ImGui::DragFloat3("Rotation x/y/z (deg)", r, 0.5f, -360.0f, 360.0f, "%.1f")) { c.rotX = r[0]; c.rotY = r[1]; c.rotZ = r[2]; }
        ImGui::TextDisabled("The flow runs along +x. The domain is sized from the model's bounds, so scale does not matter.");
        ImGui::TextDisabled("Model paths are looked up in the models folder first, then relative to the project root.");
    }

    // ---------------- domain
    if (ImGui::CollapsingHeader("Domain and resolution", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SetNextItemWidth(200); ImGui::InputInt("Cells along the body", &c.carCells, 1, 8);
        c.carCells = std::max(8, std::min(256, c.carCells));
        ImGui::SetNextItemWidth(200); ImGui::DragFloat("Upstream margin (body lengths)", &c.upstream, 0.05f, 0.25f, 30.0f, "%.2f");
        ImGui::SetNextItemWidth(200); ImGui::DragFloat("Downstream margin", &c.downstream, 0.05f, 0.5f, 40.0f, "%.2f");
        ImGui::SetNextItemWidth(200); ImGui::DragFloat("Side margin (each side)", &c.side, 0.05f, 0.25f, 30.0f, "%.2f");
        ImGui::SetNextItemWidth(200); ImGui::DragFloat("Margin above", &c.above, 0.05f, 0.25f, 30.0f, "%.2f");
        ImGui::SetNextItemWidth(200); ImGui::InputInt("Gap under the body (cells)", &c.groundGap, 1, 10);
        c.groundGap = std::max(1, c.groundGap);
        ImGui::Text("Walls (checked = free-slip, unchecked = no-slip):");
        slipBit(c, "floor", 1); ImGui::SameLine(); slipBit(c, "ceiling", 2); ImGui::SameLine(); slipBit(c, "side z=0", 4); ImGui::SameLine(); slipBit(c, "side z=max", 8);
        ImGui::SetNextItemWidth(200); ImGui::InputInt("GPU memory budget (MB)", &c.vramBudgetMB, 256, 1024);
        c.vramBudgetMB = std::max(512, c.vramBudgetMB);
        ImGui::SetNextItemWidth(200); ImGui::DragFloat("Body height / length (estimate only)", &c.estH, 0.01f, 0.05f, 3.0f, "%.2f");
        ImGui::SetNextItemWidth(200); ImGui::DragFloat("Body width / length (estimate only)", &c.estW, 0.01f, 0.05f, 3.0f, "%.2f");
        ImGui::TextDisabled("The two estimate fields only make the node count above realistic; the exact grid is printed by SimGL.");
    }

    // ---------------- flow
    if (ImGui::CollapsingHeader("Flow", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SetNextItemWidth(200); ImGui::DragFloat("Inlet velocity u_inlet (lattice)", &c.uInlet, 0.001f, 0.005f, 0.2f, "%.3f");
        ImGui::SetNextItemWidth(300); ImGui::SliderFloat("omega = 1/tau", &c.omega, 0.55f, 1.99f, "%.4f");
        ImGui::SetNextItemWidth(200); ImGui::InputDouble("Target Re", &a.targetRe, 1.0, 10.0, "%.1f");
        ImGui::SameLine();
        if (ImGui::Button("Set omega from Re")) c.omega = std::max(0.55f, std::min(1.99f, SimConfig::omegaForRe(std::max(0.1, a.targetRe), c.carCells, c.uInlet)));
        ImGui::TextDisabled("Re = u_inlet x (cells+1) / nu. For a fixed Re, more cells means a larger nu (smaller omega).");
        ImGui::Checkbox("Start in uniform flow (no inlet ramp)", &c.uniformStart);
        ImGui::BeginDisabled(c.uniformStart);
        ImGui::SetNextItemWidth(200); ImGui::InputInt("Inlet ramp steps", &c.rampSteps, 100, 1000);
        ImGui::EndDisabled();
        c.rampSteps = std::max(0, c.rampSteps);
        ImGui::Checkbox("Empty tunnel (no body, reads the clean approach velocity)", &c.emptyTunnel);
    }

    // ---------------- collision
    if (ImGui::CollapsingHeader("Collision and stability", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SetNextItemWidth(300);
        if (ImGui::BeginCombo("Collision operator", SimConfig::collisionName(c.collision))) {
            for (int m = 0; m < 4; ++m) if (ImGui::Selectable(SimConfig::collisionName(m), c.collision == m)) c.collision = m;
            ImGui::EndCombo();
        }
        ImGui::BeginDisabled(c.collision == 0);
        ImGui::SetNextItemWidth(300); ImGui::SliderFloat("Smagorinsky Cs (0 = off)", &c.smagorinskyCs, 0.0f, 0.25f, "%.3f");
        ImGui::EndDisabled();
        ImGui::BeginDisabled(c.collision != 3);
        ImGui::Checkbox("'Magic' MRT wall rates (wall at the halfway point for any viscosity)", &c.mrtMagic);
        ImGui::EndDisabled();
        ImGui::SetNextItemWidth(200); ImGui::DragFloat("Speed cap |u| (stability guard)", &c.uLimit, 0.005f, 0.1f, 0.5f, "%.3f");
        ImGui::SetNextItemWidth(200); ImGui::InputInt("Sponge layer (cells, 0 = off)", &c.spongeCells, 1, 10);
        c.spongeCells = std::max(0, c.spongeCells);
        ImGui::SetNextItemWidth(200); ImGui::DragFloat("Sponge rate", &c.spongeRate, 0.005f, 0.0f, 0.5f, "%.3f");
        ImGui::TextDisabled("Laminar validation (Re < ~100): MRT + magic rates + Cs = 0. Under-resolved high Re: regularized + Cs 0.15-0.17.");
    }

    if (ImGui::CollapsingHeader("Voxel clean-up")) {
        ImGui::Checkbox("Fill the inside of leaky meshes (cabin, engine bay)", &c.sealCavities);
        ImGui::SetNextItemWidth(200); ImGui::SliderInt("Close thin fluid slots (passes, 0 = off)", &c.closeGapPasses, 0, 3);
    }

    if (ImGui::CollapsingHeader("Measurement and display")) {
        ImGui::SetNextItemWidth(200); ImGui::SliderInt("Simulation steps per frame", &c.stepsPerFrame, 1, 64);
        ImGui::SetNextItemWidth(200); ImGui::InputInt("Cd averaging window (steps)", &c.avgWindowSteps, 100, 1000);
        c.avgWindowSteps = std::max(100, c.avgWindowSteps);
        ImGui::SetNextItemWidth(200); ImGui::InputInt("Steps until the solution settles", &c.settleSteps, 500, 5000);
        c.settleSteps = std::max(0, c.settleSteps);
        ImGui::SameLine();
        if (ImGui::Button("Auto (15 body lengths)")) c.settleSteps = c.autoSettleSteps(15.0);
        ImGui::TextDisabled("Cd, Cl and Cs are not reported or averaged before step %d (inlet ramp %d + settle %d). One body length of flow = %.0f steps; a wake needs ~10-20.",
            (c.uniformStart ? 0 : c.rampSteps) + c.settleSteps, c.uniformStart ? 0 : c.rampSteps, c.settleSteps, c.stepsPerBodyLength());
        ImGui::SetNextItemWidth(200); ImGui::InputDouble("Reference Cd (0 = none)", &c.cdRef, 0.01, 0.1, "%.3f");
    }
}

// ------------------------------------------------------------------ Results tab
static ImU32 lineColor(const std::string& l)
{
    if (l.rfind("[SIM]", 0) == 0 || l.find("DIVERGED") != std::string::npos || l.find("STOP") != std::string::npos) return IM_COL32(255, 110, 100, 255);
    if (l.find("WARNING") != std::string::npos || l.find("note:") != std::string::npos) return IM_COL32(255, 215, 90, 255);
    if (l.rfind("[ref]", 0) == 0) return IM_COL32(120, 220, 140, 255);
    if (l.rfind("[Cd]", 0) == 0) return IM_COL32(120, 210, 255, 255);
    if (l.rfind("[launcher]", 0) == 0) return IM_COL32(180, 160, 255, 255);
    if (l.rfind("[limiter]", 0) == 0) return IM_COL32(255, 170, 90, 255);
    return IM_COL32(205, 205, 205, 255);
}

static void kv(const char* k, const char* fmt, ...)
{
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0); ImGui::TextDisabled("%s", k);
    ImGui::TableSetColumnIndex(1);
    char buf[256];
    va_list ap; va_start(ap, fmt); std::vsnprintf(buf, sizeof(buf), fmt, ap); va_end(ap);
    ImGui::TextUnformatted(buf);
}

static void drawResults(App& a)
{
    const logparse::Live& L = a.live;
    const bool running = a.proc.running();

    if (running) ImGui::TextColored(ImVec4(0.5f, 1.0f, 0.5f, 1.0f), "RUNNING"); else ImGui::TextDisabled("not running");
    ImGui::SameLine();
    ImGui::Text("   %s", a.viewingRun.empty() ? "(no run yet - press Run simulation)" : a.viewingRun.c_str());
    ImGui::SameLine(); ImGui::Dummy(ImVec2(20, 0)); ImGui::SameLine();
    if (ImGui::Button("Stop")) a.proc.stop();
    ImGui::SameLine();
    if (ImGui::Button("Clear view")) clearResults(a);
    ImGui::SameLine();
    {
        const std::string label = a.pastIdx >= 0 && a.pastIdx < (int)a.pastRuns.size() ? a.pastRuns[a.pastIdx] : "past runs...";
        ImGui::SetNextItemWidth(330);
        if (ImGui::BeginCombo("##past", label.c_str())) {
            for (int i = 0; i < (int)a.pastRuns.size(); ++i) if (ImGui::Selectable(a.pastRuns[i].c_str(), i == a.pastIdx)) a.pastIdx = i;
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(a.pastIdx < 0 || running);
        if (ImGui::Button("View")) loadPastRun(a, a.pastRuns[a.pastIdx]);
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("Refresh")) scanRuns(a);
    }

    if (!L.lastAlert.empty()) ImGui::TextColored(ImVec4(1.0f, 0.5f, 0.45f, 1.0f), "%s", L.lastAlert.c_str());
    if (L.diverged || L.stopped) ImGui::TextColored(ImVec4(1.0f, 0.5f, 0.45f, 1.0f), "The simulation stopped / diverged: press R in the SimGL window to restart it, or lower omega / u_inlet / raise Cs.");

    ImGui::Separator();
    const float leftW = 400.0f * ImGui::GetIO().FontGlobalScale;
    ImGui::BeginChild("live", ImVec2(leftW, 0), false);
    ImGui::SeparatorText("Live values");
    if (ImGui::BeginTable("kv", 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("k", ImGuiTableColumnFlags_WidthFixed, 140.0f * ImGui::GetIO().FontGlobalScale);
        ImGui::TableSetupColumn("v");
        kv("step", "%llu", L.step);
        kv("Re / tau", "%.1f / %.4f", L.Re, L.tau);
        if (L.settling) {
            ImGui::TableNextRow(); ImGui::TableSetColumnIndex(0); ImGui::TextDisabled("settling"); ImGui::TableSetColumnIndex(1);
            ImGui::ProgressBar(L.settleTotal ? (float)((double)L.settleStep / (double)L.settleTotal) : 0.0f, ImVec2(-1, 0));
        }
        if (L.hasCd) {
            kv("Cd (instant)", "%.4f", L.Cd);
            kv("Cd (window avg)", "%.4f   spread %.2f%%", L.CdAvg, 100.0 * L.spread);
            kv("Cl / Cs", "%.4f / %.4f", L.Cl, L.Cs);
            kv("force x / y / z", "%.4f  %.4f  %.4f", L.Fx, L.Fy, L.Fz);
        }
        if (L.hasRef) {
            kv("reference Cd", "%.3f", L.refCd);
            ImGui::TableNextRow(); ImGui::TableSetColumnIndex(0); ImGui::TextDisabled("error vs reference"); ImGui::TableSetColumnIndex(1);
            const double e = std::abs(L.refErrPct);
            ImGui::TextColored(e < 3 ? ImVec4(0.5f, 1.0f, 0.5f, 1) : e < 8 ? ImVec4(1.0f, 0.9f, 0.4f, 1) : ImVec4(1.0f, 0.5f, 0.45f, 1), "%+.1f %%", L.refErrPct);
            kv("window drift", "%+.2f %%", 100.0 * L.drift);
            ImGui::TableNextRow(); ImGui::TableSetColumnIndex(0); ImGui::TextDisabled("converged?"); ImGui::TableSetColumnIndex(1);
            ImGui::TextColored(L.converged ? ImVec4(0.5f, 1.0f, 0.5f, 1) : ImVec4(1.0f, 0.9f, 0.4f, 1), "%s", L.converged ? "yes" : "not yet - do not read Cd");
        }
        if (L.hasHealth) {
            kv("rho range", "%.4f .. %.4f", L.rhoMin, L.rhoMax);
            kv("max |u| (Mach)", "%.4f (%.2f)", L.uMax, L.mach);
            kv("non-finite nodes", "%llu", L.nonFinite);
        }
        if (L.hasLimiter) kv("limiter nodes", "%d now, peak %d", L.limiterNodes, L.limiterPeak);
        if (L.hasApproach) kv("approach velocity", "%.4f = %.2f x u_inlet", L.uProbe, L.uProbeRatio);
        if (L.hasGpu) kv("GPU", "%.3f ms/step  %.0f MLUPS", L.msPerStep, L.mlups);
        ImGui::EndTable();
    }
    if (!L.setup.empty() && ImGui::CollapsingHeader("Setup report")) {
        for (const auto& s : L.setup) ImGui::TextWrapped("%s", s.c_str());
    }
    if (ImGui::CollapsingHeader("Keys in the SimGL window")) {
        ImGui::TextWrapped("P pause | N one step | R restart | V field | C slice | X slice axis | , . move slice | T tracers | M model | G grid | I interior lines | [ ] stride | PgUp/PgDn steps per frame | - = omega | O collision | B sponge | K save Cd history");
    }
    ImGui::EndChild();

    ImGui::SameLine();
    ImGui::BeginChild("right", ImVec2(0, 0), false);
    ImGui::SeparatorText("Cd history");
    drawCdPlot(a.hist, L.hasRef ? L.refCd : (a.cfg.cdRef > 0 ? a.cfg.cdRef : 0.0), ImVec2(-1, 190.0f * ImGui::GetIO().FontGlobalScale));
    ImGui::SeparatorText("Console output");
    ImGui::Checkbox("Auto-scroll", &a.autoScroll);
    ImGui::SameLine();
    a.filter.Draw("Filter (e.g. Cd,health,-gpu)", 280.0f);
    ImGui::BeginChild("log", ImVec2(0, 0), true, ImGuiWindowFlags_HorizontalScrollbar);
    {
        std::vector<int> idx; idx.reserve(a.log.size());
        const bool filtering = a.filter.IsActive();
        for (int i = 0; i < (int)a.log.size(); ++i) if (!filtering || a.filter.PassFilter(a.log[i].c_str())) idx.push_back(i);
        ImGuiListClipper clip; clip.Begin((int)idx.size());
        while (clip.Step())
            for (int k = clip.DisplayStart; k < clip.DisplayEnd; ++k) {
                const std::string& l = a.log[idx[k]];
                ImGui::PushStyleColor(ImGuiCol_Text, lineColor(l));
                ImGui::TextUnformatted(l.c_str());
                ImGui::PopStyleColor();
            }
        if (a.autoScroll && ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 40.0f) ImGui::SetScrollHereY(1.0f);
    }
    ImGui::EndChild();
    ImGui::EndChild();
}

// ------------------------------------------------------------------ main
int main(int argc, char** argv)
{
    App app;
    app.exeDir = procrun::selfExeDir().empty() ? fs::current_path() : fs::path(procrun::selfExeDir());
    fs::path startDir = app.exeDir;
    std::string modelsArg;                                            // --models <folder> overrides the saved setting for this session
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--root") startDir = fs::path(argv[i + 1]);
        else if (std::string(argv[i]) == "--models") modelsArg = argv[i + 1];
    }
    app.root = findRoot(startDir);
    app.presetDir = app.root / "presets";
    app.runsDir = app.root / "runs";
    app.settingsFile = app.exeDir / "launcher.ini";
#ifdef _WIN32
    app.simExe = app.exeDir / "D3Q19LBM.exe";
#else
    app.simExe = app.exeDir / "SimGL";
#endif

    if (!glfwInit()) { std::cerr << "glfwInit failed\n"; return -1; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif
    float xs = 1.0f, ys = 1.0f;
    if (GLFWmonitor* mon = glfwGetPrimaryMonitor()) glfwGetMonitorContentScale(mon, &xs, &ys);
    GLFWwindow* window = glfwCreateWindow((int)(1280 * xs), (int)(840 * xs), "SimGL Launcher", nullptr, nullptr);
    if (!window) { std::cerr << "cannot create the launcher window (OpenGL 3.3 needed)\n"; glfwTerminate(); return -1; }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    if (!gladLoadGL()) {
        std::cerr << "Failed to initialize GLAD\n";
        glfwTerminate();
        return -1;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    ImGui::StyleColorsDark();
    ImGui::GetStyle().ScaleAllSizes(xs);
    io.FontGlobalScale = xs;
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    // models folder: --models argument, else the saved setting, else <launcher folder>/models
    {
        fs::path md;
        if (!modelsArg.empty()) md = normalizeDir(app, modelsArg);
        else {
            const std::string saved = readSetting(app.settingsFile, "models_dir");
            if (!saved.empty()) md = normalizeDir(app, saved);
        }
        setModelsDir(app, md, false);
    }
    loadPresets(app);
    scanRuns(app);
    setStatus(app, "project root: " + app.root.string() + "   |   models folder: " + app.modelsDir.string());

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        pumpProcess(app);

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::Begin("##root", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoBringToFrontOnFocus);

        const float footer = ImGui::GetFrameHeightWithSpacing() * 2.6f;
        if (ImGui::BeginTabBar("tabs")) {
            if (ImGui::BeginTabItem("Setup")) {
                ImGui::BeginChild("setup", ImVec2(0, -footer), false);
                drawSetup(app);
                ImGui::EndChild();
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Results", nullptr, app.gotoResults ? ImGuiTabItemFlags_SetSelected : 0)) {
                app.gotoResults = false;
                ImGui::BeginChild("results", ImVec2(0, -footer), false);
                drawResults(app);
                ImGui::EndChild();
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }

        ImGui::Separator();
        const bool running = app.proc.running();
        ImGui::BeginDisabled(running);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.12f, 0.55f, 0.22f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.16f, 0.68f, 0.28f, 1.0f));
        if (ImGui::Button("  RUN SIMULATION  ", ImVec2(0, ImGui::GetFrameHeight() * 1.4f))) startRun(app);
        ImGui::PopStyleColor(2);
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(!running);
        if (ImGui::Button("Stop", ImVec2(0, ImGui::GetFrameHeight() * 1.4f))) app.proc.stop();
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::TextColored(app.statusColor, "%s", app.status.c_str());
        ImGui::End();

        ImGui::Render();
        int w, h; glfwGetFramebufferSize(window, &w, &h);
        glViewport(0, 0, w, h);
        glClearColor(0.08f, 0.09f, 0.10f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }

    app.proc.stop();                       // closing the launcher closes the simulation it started
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}