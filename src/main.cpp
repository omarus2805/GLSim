//------- Ignore this ----------
#include <filesystem>
namespace fs = std::filesystem;
//------------------------------
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include "Model.h" 
#include "shaderClass.h"
#include <glm/gtx/transform.hpp>
#include "Camera.h"
#include <glm/gtc/type_ptr.hpp>

#include "Voxelizer.h"   
#include "GPUVoxelizer.h"
#include "LBMGrid.h"
#include "LBMSolver.h"
#include "LBMVisualizer.h"
#include "SimConfig.h"
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <string>

const unsigned int width = 800;
const unsigned int height = 800;

// Launcher entry point:
//   SimGL [--config run.ini] [--root <project dir>] [--out <results dir>] [--no-viz]
// --no-viz starts with the flow visualizer (slice + tracers) off and not even allocated; F switches it on later.
// The launcher passes those arguments. If it doesn't, we fall back to the built-in
// "sphere Re~20" preset, which is also the quickest way to check that the build still works.
int main(int argc, char** argv)
{
	// stdout is piped into the launcher. Without this it gets fully buffered, and the launcher
	// sees nothing until the process exits - which looks exactly like a hang.
	std::setvbuf(stdout, nullptr, _IONBF, 0);

	// ---- run configuration ----
	fs::path cfgPath, rootDir, outDir;
	bool noViz = false;
	for (int i = 1; i < argc; ++i) {
		const std::string a = argv[i];
		if (a == "--config" && i + 1 < argc) cfgPath = argv[++i];
		else if (a == "--root" && i + 1 < argc) rootDir = argv[++i];
		else if (a == "--out" && i + 1 < argc) outDir = argv[++i];
		else if (a == "--no-viz") noViz = true;
	}
	simcfg::SimConfig cfg = simcfg::builtinPresets()[1];
	if (!cfgPath.empty() && !simcfg::SimConfig::load(cfgPath, cfg)) {
		std::cout << "[SIM] cannot read the config file " << cfgPath.string() << std::endl;
		return -1;
	}
	// Project root is the folder that has both models/ and shaders/. Visual Studio starts us in the
	// project folder, explorer/double-click starts us somewhere else, so search upward from cwd first
	// and from the exe folder second. Everything below is resolved relative to this root.
	if (rootDir.empty()) rootDir = simcfg::findProjectRoot(fs::current_path());
	if (rootDir.empty() && argc > 0) rootDir = simcfg::findProjectRoot(fs::absolute(fs::path(argv[0])).parent_path());
	if (rootDir.empty()) {
		std::cout << "[SIM] cannot find the project root: no folder containing both models/ and shaders/ above " << fs::current_path().string()
			<< " (start with --root <folder> or run it from inside the project)" << std::endl;
		return -1;
	}
	{ std::error_code ec; fs::current_path(rootDir, ec); }
	std::cout << "[config] project root: " << rootDir.string() << std::endl;
	std::cout << "[preset] " << cfg.name << std::endl;
	std::cout << "[config] " << cfg.carCells << " cells, margins up/down/side/above " << cfg.upstream << "/" << cfg.downstream << "/" << cfg.side << "/" << cfg.above
		<< ", gap " << cfg.groundGap << ", walls " << cfg.slipMask << ", u " << cfg.uInlet << ", omega " << cfg.omega << " (Re ~ " << cfg.Re() << ")"
		<< ", collision " << LBMSolver::CollisionName(cfg.collision) << " Cs " << cfg.smagorinskyCs << (cfg.mrtMagic ? " magic" : "")
		<< ", model " << cfg.model << std::endl;

	glfwInit();

	glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
	glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
	glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

	GLFWwindow* window = glfwCreateWindow(width, height, "SimGL", NULL, NULL);
	if (window == NULL)
	{
		std::cout << "Failed to create GLFW window" << std::endl;
		glfwTerminate();
		return -1;
	}
	glfwMakeContextCurrent(window);

	gladLoadGL();
	glViewport(0, 0, width, height);

	// Textured car pass.
	Shader shaderProgram("shaders/default.vert", "shaders/default.frag");

	// Solid-colour overlay for the wireframe and the vertex points.
	Shader overlayShader("shaders/overlay.vert", "shaders/overlay.frag");

	// Lattice lines. These read the GPU flag buffer directly instead of rebuilding geometry on the CPU.
	Shader gridShader("shaders/gridlines.vert", "shaders/gridlines.frag");

	// Slice plane (speed / pressure / vorticity) and tracer particles.
	Shader sliceShader("shaders/slice.vert", "shaders/slice.frag");
	Shader particleShader("shaders/particles.vert", "shaders/particles.frag");

	// One light is enough here; we are looking at a car in a tunnel, not doing product renders.
	glm::vec4 lightColor = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);
	glm::vec3 lightPos = glm::vec3(0.5f, 0.5f, 0.5f);

	shaderProgram.Activate();
	glUniform4f(glGetUniformLocation(shaderProgram.ID, "lightColor"), lightColor.x, lightColor.y, lightColor.z, lightColor.w);
	glUniform3f(glGetUniformLocation(shaderProgram.ID, "lightPos"), lightPos.x, lightPos.y, lightPos.z);

	glEnable(GL_DEPTH_TEST);
	Camera camera(width, height, glm::vec3(0.0f, 0.5f, 3.0f));

	// Needed by the particle shader for tracer point size.
	glEnable(GL_PROGRAM_POINT_SIZE);
	// Drivers still honour this even though core profile deprecated wide lines.
	glLineWidth(1.5f);

	// Model path comes from the preset. Relative paths are relative to the project root,
	// so "models/car.obj" works no matter where the process was started.
	fs::path fullPath = fs::path(cfg.model).is_absolute() ? fs::path(cfg.model) : rootDir / cfg.model;
	fullPath = fullPath.make_preferred();
	{
		std::error_code ec;
		std::cout << "[config] working directory: " << fs::current_path(ec).string() << std::endl;
		std::cout << "[config] model file: " << fullPath.string() << std::endl;
		if (!fs::is_regular_file(fullPath, ec)) {
			std::cout << "[SIM] model not found: " << fullPath.string() << (fs::is_directory(fullPath, ec) ? "  (that is a folder, not a file)" : "")
				<< "\n[SIM] check the 'model =' line of the preset (path relative to " << rootDir.string() << ") or pick the file in the launcher" << std::endl;
			glfwTerminate();
			return -1;
		}
		std::cout << "[config] model file found (" << fs::file_size(fullPath, ec) << " bytes), importing..." << std::endl;
	}
	Model model(fullPath.string().c_str());
	if (model.mesh_list.empty()) {
		std::cout << "[SIM] the file was found but the importer produced no meshes. Look for an importer error printed just above; "
			"the file may be corrupt, in an unsupported format/version, or its textures may be missing." << std::endl;
		glfwTerminate();
		return -1;
	}
	{
		size_t tris = 0; for (const auto& m : model.mesh_list) tris += m.vert_indices.size() / 3;
		std::cout << "[config] model loaded: " << model.mesh_list.size() << " meshes, " << tris << " triangles" << std::endl;
	}
	glEnable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

	// Keep this outside the render loop. The voxelizer has to use exactly the same transform as the
	// draw pass, otherwise the flow field ends up visually detached from the car mesh.
	glm::mat4 modelMatrix = glm::rotate(glm::mat4(1.0f), glm::radians(cfg.rotZ), glm::vec3(0.0f, 0.0f, 1.0f))
		* glm::rotate(glm::mat4(1.0f), glm::radians(cfg.rotY), glm::vec3(0.0f, 1.0f, 0.0f))
		* glm::rotate(glm::mat4(1.0f), glm::radians(cfg.rotX), glm::vec3(1.0f, 0.0f, 0.0f));

	// ------------------------------------------------------------------
	// GPU LBM setup:
	//   1. Voxelize the car mesh with geometry shaders -> solid mask.
	//   2. gridgen.comp turns that mask into lattice flags + equilibrium populations.
	// ------------------------------------------------------------------
	// All run settings live in the preset file. The shader paths are the only things hardcoded here.
	// ------------------------------------------------------------------
	GPUVoxelizeParams voxParams;
	voxParams.carCells = cfg.carCells;
	voxParams.upstream = cfg.upstream;
	voxParams.downstream = cfg.downstream;
	voxParams.side = cfg.side;
	voxParams.above = cfg.above;
	voxParams.groundGapCells = cfg.groundGap;
	voxParams.vertPath = "shaders/voxelize.vert";
	voxParams.geomPath = "shaders/voxelize.geom";
	voxParams.fragPath = "shaders/voxelize.frag";

	// VRAM budget for the flow solver. The in-place solver is roughly 96 B/node
	// (76 populations + 4 flags + 16 moments). We divide by 115 instead of 96 to leave headroom
	// for the voxelizer's temporary texture, tracers and the framebuffer.
	// Rough guide: 4096 MB -> ~35M nodes, 8192 MB -> ~70M, 16384 MB -> ~140M.
	const size_t vramBudgetMB = (size_t)cfg.vramBudgetMB;
	voxParams.maxNodes = (size_t)((double)vramBudgetMB * 1.0e6 / 115.0);

	VoxelResult voxels = voxelizeModelGPU(model, modelMatrix, voxParams);

	// Non-watertight meshes (cabin, engine bay, wheel wells) leave "fluid" cells inside the body.
	// Flow then leaks through the body and every force reading is suspect. For a sphere this prints 0.
	const bool sealBodyCavities = cfg.sealCavities;
	if (voxels.valid() && sealBodyCavities) {
		const size_t sealed = fillShadowedCavities(voxels.mask, voxels.NX, voxels.NY, voxels.NZ);
		std::cout << "[Voxelizer] sealed " << sealed << " fluid voxels inside the body (open along no axis)\n";
	}

	// Close one-cell slots in the voxelized body (grilles, panel gaps, wheel arches). A single fluid
	// cell between two bounce-back walls cannot carry a resolved flow and is a common source of
	// negative populations at high Re. Prints 0 for a sphere.
	const int closeGapPasses = cfg.closeGapPasses;      // 0 = off; 1 closes 1-cell slots, 2 also 2-cell slots
	if (voxels.valid() && closeGapPasses > 0) {
		const size_t added = closeThinFluidGaps(voxels.mask, voxels.NX, voxels.NY, voxels.NZ, closeGapPasses);
		std::cout << "[Voxelizer] closed " << added << " fluid voxels inside thin slots of the body\n";
	}

	// Lattice-unit inlet velocity. Keep well below ~0.1 or the low-Mach assumption starts lying.
	const float uInlet = cfg.uInlet;

	// true  = start the whole tunnel in uniform flow at uInlet and do not ramp the inlet. Starting at rest
	//         and ramping means accelerating the entire fluid column, which launches a pressure wave
	//         that rings between inlet and outlet and swamps Cd.
	// false = old behaviour: start at rest and smootherstep-ramp the inlet.
	const bool uniformStart = cfg.uniformStart;

	// true = same tunnel geometry, but with the body removed. Use it once to read the clean approach
	// velocity from the [approach] line. Cd is meaningless in this mode.
	const bool emptyTunnel = cfg.emptyTunnel;

	// Free-slip domain walls (bit mask): 1 floor, 2 ceiling, 4 side z=0, 8 side z=NZ-1; 0 = all no-slip.
	//   0  : closed no-slip tunnel (default; strong wall boundary layers at low Re)
	//   14 : free-slip ceiling + sides, no-slip floor  (open-road style, good for the car)
	//   15 : everything free-slip                      (sphere / body validation in a centred box)
	const int slipMask = cfg.slipMask;

	LBMGrid        lbmGrid;
	LBMSolver      solver;
	LBMVisualizer  vis;

	// Master switch for the flow visualizer (F). Off = the tracers are not advected and neither the tracers nor the slice
	// are drawn. The visualizer is only allocated once it is wanted, so --no-viz also saves its GPU memory and start-up scan.
	bool vizEnabled = !noViz;
	bool visInited = false;
	auto startVis = [&]() {
		visInited = vis.Init(lbmGrid, voxels, solver.macroSSBO, uInlet, 400, 600, "shaders/particles.comp");
		if (!visInited) std::cout << "Visualizer could not be started (is shaders/particles.comp there?)" << std::endl;
		};

	// Rebuilds grid flags + equilibrium populations, then the solver and visualizer on top of them.
	// Used at startup and by R.
	auto buildSimulation = [&]() {
		vis.Delete();
		visInited = false;
		solver.Delete();
		VoxelResult gridVox = voxels;
		if (emptyTunnel) std::fill(gridVox.mask.begin(), gridVox.mask.end(), 0u);
		if (!lbmGrid.Build(gridVox, uniformStart ? uInlet : 0.0f, "shaders/gridgen.comp")) {   // 0: start at rest, the solver ramps u_inlet up
			std::cout << "LBM grid could not be built (is shaders/gridgen.comp there?)" << std::endl;
			return;
		}
		if (!solver.Init(lbmGrid, uInlet, "shaders/lbm_step.comp", uniformStart ? uInlet : 0.0f)) {
			std::cout << "LBM solver could not be started (is shaders/lbm_step.comp there?)" << std::endl;
			return;
		}
		solver.slipMask = slipMask;
		solver.omega = cfg.omega;
		solver.collisionMode = cfg.collision;
		solver.smagorinskyCs = cfg.smagorinskyCs;
		solver.mrtMagic = cfg.mrtMagic;        // s_q = s_m = 8(2-omega)/(8-omega): wall at the halfway point for any viscosity
		solver.uLimit = cfg.uLimit;
		solver.spongeCells = cfg.spongeCells;
		solver.spongeRate = cfg.spongeRate;
		solver.settleSteps = cfg.settleSteps;
		solver.rampSteps = uniformStart ? 0 : cfg.rampSteps;
		solver.avgWindowSteps = cfg.avgWindowSteps;
		solver.setbody(voxels);             // frontal area for Cd / Cl / Cs
		if (vizEnabled) startVis();
		};
	buildSimulation();

	lbmGrid.visible = false;            // slice + tracers are the default view; G brings the lattice lines back

	bool showModel = true;
	bool paused = false;
	int  stepsPerFrame = cfg.stepsPerFrame;
	bool keyPrev[GLFW_KEY_LAST + 1] = {};
	auto keyHit = [&](int key) {
		bool now = glfwGetKey(window, key) == GLFW_PRESS;
		bool hit = now && !keyPrev[key];
		keyPrev[key] = now;
		return hit;
		};
	auto keyHeld = [&](int key) { return glfwGetKey(window, key) == GLFW_PRESS; };

	double lastTitleTime = glfwGetTime();
	uint64_t lastTitleSteps = 0;
	double lastReportTime = 0.0;

	// before rendering loop
	float nearPlane = 0.1f;
	float farPlane = 1000.0f;

	float deltaTime = 0.0f;
	float lastFrame = 0.0f;

	// Main while loop
	while (!glfwWindowShouldClose(window))
	{
		float currentFrame = glfwGetTime();
		deltaTime = currentFrame - lastFrame;
		lastFrame = currentFrame;

		// Don't let a debugger pause or a window drag turn one frame into a huge dt.
		if (deltaTime > 0.25f) {
			deltaTime = 0.25f;
		}

		// Controls
		//   G grid lines | I interior lines | [ ] line stride | M show/hide car
		//   P pause | N single step (paused) | R restart simulation
		//   F flow visualizer on/off (master switch) | V field (speed/pressure/vorticity) | C slice on/off | X slice axis | , . move slice
		//   T tracers on/off | PageUp/PageDown steps per frame | - = omega | O cycle collision (BGK, BGK+Smag, regularized, MRT) | B sponge on/off | K save Cd history (cd_history.csv)
		if (keyHit(GLFW_KEY_G))             lbmGrid.visible = !lbmGrid.visible;
		if (keyHit(GLFW_KEY_I))             lbmGrid.showInterior = !lbmGrid.showInterior;
		if (keyHit(GLFW_KEY_M))             showModel = !showModel;
		if (keyHit(GLFW_KEY_LEFT_BRACKET))  lbmGrid.stride = std::max(1, lbmGrid.stride - 1);
		if (keyHit(GLFW_KEY_RIGHT_BRACKET)) lbmGrid.stride = std::min(32, lbmGrid.stride + 1);

		if (keyHit(GLFW_KEY_P))             paused = !paused;
		if (keyHit(GLFW_KEY_R))             buildSimulation();
		if (keyHit(GLFW_KEY_F)) {
			vizEnabled = !vizEnabled;
			if (vizEnabled && !visInited && solver.Ready()) startVis();   // first use after --no-viz
			std::cout << "[main] flow visualizer " << (vizEnabled ? "on" : "off") << std::endl;
		}
		if (keyHit(GLFW_KEY_V) && vizEnabled)  vis.CycleField();
		if (keyHit(GLFW_KEY_C) && vizEnabled)  vis.showSlice = !vis.showSlice;
		if (keyHit(GLFW_KEY_X) && vizEnabled)  vis.CycleAxis();
		if (keyHit(GLFW_KEY_T) && vizEnabled)  vis.showParticles = !vis.showParticles;   // off = tracers are neither drawn nor simulated
		if (keyHit(GLFW_KEY_K)) {
			const std::string csv = (outDir.empty() ? fs::path("cd_history.csv") : outDir / "cd_history.csv").string();
			std::cout << (solver.SaveHistory(csv) ? "[main] wrote " : "[main] could not write ") << csv << "\n";
		}
		if (vizEnabled && keyHeld(GLFW_KEY_COMMA))   vis.MoveSlice(-1);
		if (vizEnabled && keyHeld(GLFW_KEY_PERIOD))  vis.MoveSlice(+1);
		if (keyHit(GLFW_KEY_PAGE_UP))       stepsPerFrame = std::min(64, stepsPerFrame + 1);
		if (keyHit(GLFW_KEY_PAGE_DOWN))     stepsPerFrame = std::max(1, stepsPerFrame - 1);
		if (keyHit(GLFW_KEY_EQUAL))         solver.omega = std::min(solver.collisionMode > 0 ? 1.99f : 1.95f, solver.omega + 0.05f);
		if (keyHit(GLFW_KEY_O)) {
			solver.collisionMode = (solver.collisionMode + 1) % 4;
			std::printf("[solver] collision mode %d: %s\n", solver.collisionMode, LBMSolver::CollisionName(solver.collisionMode));
			if (solver.collisionMode == 3)
				std::printf("[solver] MRT ghost rates: bulk %.2f eps %.2f q %.2f pi %.2f m %.2f (bulk viscosity %.5f)\n",
					solver.mrtRateBulk, solver.mrtRateEps, solver.mrtRateQ, solver.mrtRatePi, solver.mrtRateM,
					solver.BulkViscosityMRT());
		}
		if (keyHit(GLFW_KEY_B)) {
			solver.spongeCells = solver.spongeCells > 0 ? 0 : 40;
			std::printf("[solver] acoustic sponge %s (%d cells, rate %.2f)\n", solver.spongeCells > 0 ? "ON" : "OFF", solver.spongeCells, solver.spongeRate);
		}
		if (keyHit(GLFW_KEY_MINUS))         solver.omega = std::max(0.55f, solver.omega - 0.05f);

		// ---- advance the simulation ----
		{
			int n = paused ? 0 : stepsPerFrame;
			if (paused && keyHit(GLFW_KEY_N)) n = 1;
			if (n > 0 && solver.Ready()) {
				solver.Step(n);
				// Tracers move by a fixed amount per frame, independent of steps/frame, so they don't
				// suddenly teleport when you change the simulation speed.
				if (vizEnabled && visInited && vis.showParticles)
					vis.UpdateParticles(vis.tracerSpeed * (float)n / (float)stepsPerFrame, solver.CurrentInlet());
			}
		}

		// A bad force read-back is a hard stop. Do not silently turn it into zero - that hides a diverged
		// run and makes the Cd numbers look plausible when they are not.
		if ((solver.forceNonFinite || solver.forceTagMismatch) && !paused) {
			paused = true;
			const LBMSolver::Health hl = solver.CheckHealth();
			if (solver.forceNonFinite)
				std::printf("[SIM] STOP at step %llu: the body force contains NaN/Inf - the field has diverged.\n", (unsigned long long)solver.stepCount);
			if (solver.forceTagMismatch)
				std::printf("[SIM] STOP at step %llu: the force dispatch did not run / read-back was stale (GPU reset or driver problem?).\n", (unsigned long long)solver.stepCount);
			std::printf("[health] rho [%.4f, %.4f]  max|u| = %.4f (Ma %.2f) at %d,%d,%d  non-finite nodes: %zu",
				hl.rhoMin, hl.rhoMax, hl.uMax, hl.mach(), hl.uMaxAt[0], hl.uMaxAt[1], hl.uMaxAt[2], hl.nonFinite);
			if (hl.nonFinite) std::printf("  first at (%d, %d, %d)", hl.nonFiniteAt[0], hl.nonFiniteAt[1], hl.nonFiniteAt[2]);
			std::printf("\n[SIM] Press R to restart.\n");
		}

		// Window title: status line, plus Cd once the inlet ramp is done. Console report every 2 s.
		if (currentFrame - lastTitleTime > 0.5) {
			const double rate = (double)(solver.stepCount - lastTitleSteps) / (currentFrame - lastTitleTime);
			char cdText[128];
			if (solver.HasCd())
				std::snprintf(cdText, sizeof(cdText), "Re %.0f | Cd %.3f (avg %.3f)", solver.Re(), solver.Cd(), solver.CdAvg());
			else
				std::snprintf(cdText, sizeof(cdText), "Re %.0f | Cd -- (ramping)", solver.Re());
			char title[300];
			std::snprintf(title, sizeof(title),
				"SimGL | step %llu (%.0f/s) | %s | omega %.2f | %s | %d steps/frame | %s%s",
				(unsigned long long)solver.stepCount, rate, cdText, solver.omega, LBMSolver::CollisionName(solver.collisionMode), stepsPerFrame,
				vizEnabled ? LBMVisualizer::FieldName(vis.field) : "viz off", paused ? " | PAUSED" : "");
			glfwSetWindowTitle(window, title);
			lastTitleTime = currentFrame;
			lastTitleSteps = solver.stepCount;

			// Console report + divergence check every 2 s.
			if (solver.Ready() && currentFrame - lastReportTime > 2.0) {
				lastReportTime = currentFrame;
				const LBMSolver::Health hl = solver.CheckHealth();

				if (solver.HasCd())
					std::printf("[Cd] step %llu  Re = %.1f (tau %.3f)  Cd = %.4f  (avg %.4f, spread %.1f%%)  Cl = %.4f  Cs = %.4f  F = (%.4f, %.4f, %.4f)\n",
						(unsigned long long)solver.stepCount, solver.Re(), solver.Tau(), solver.Cd(), solver.CdAvg(), 100.0 * solver.CdSpread(),
						solver.Cl(), solver.Cs(), solver.Force().x, solver.Force().y, solver.Force().z);
				else
					std::printf("[sim] step %llu  Re = %.1f (tau %.3f)  inlet u = %.4f (ramping)\n",
						(unsigned long long)solver.stepCount, solver.Re(), solver.Tau(), solver.CurrentInlet());

				if (solver.HasCd() && cfg.cdRef > 0.0 && !emptyTunnel)
					std::printf("[ref] Cd(avg) %.4f vs reference %.3f: %+.1f%%   window drift %+.2f%%, spread %.1f%%  %s\n",
						solver.CdAvg(), cfg.cdRef, 100.0 * (solver.CdAvg() / cfg.cdRef - 1.0), 100.0 * solver.CdDrift(), 100.0 * solver.CdSpread(),
						(std::fabs(solver.CdDrift()) < 0.005 && solver.CdSpread() < 0.01) ? "converged" : "NOT converged yet - do not read Cd");

				if (!emptyTunnel && !solver.Settled())
					std::printf("[Cd] settling: step %llu of %llu - Cd is not reported before the start-up transient is flushed out (it swings wildly, even negative)\n",
						(unsigned long long)solver.stepCount, (unsigned long long)solver.SettleSteps());
				if (!emptyTunnel && solver.Settled() && solver.HasCd() && solver.CdAvg() < 0.0)
					std::printf("[Cd] WARNING: mean Cd %.4f is negative after settling - not physical for a bluff body. Check the [Voxelizer] lines (sealed / closed voxels), "
						"the [limiter] line, and that the body does not touch the domain walls.\n", solver.CdAvg());
				if (solver.limiterNodes > 0 || solver.limiterPeak > 0)
					std::printf("[limiter] %d nodes needed the positivity / |u| guard at the last sample (peak %d)%s\n", solver.limiterNodes, solver.limiterPeak,
						solver.limiterNodes > 0 ? "  - the flow is under-resolved: raise Cs (0.15-0.17), resolution, or lower u_inlet" : "");

				std::printf("[health] rho [%.4f, %.4f] (max at %d,%d,%d)  max|u| = %.4f (Ma %.2f) at %d,%d,%d  non-finite nodes: %zu\n",
					hl.rhoMin, hl.rhoMax, hl.rhoMaxAt[0], hl.rhoMaxAt[1], hl.rhoMaxAt[2],
					hl.uMax, hl.mach(), hl.uMaxAt[0], hl.uMaxAt[1], hl.uMaxAt[2], hl.nonFinite);

				std::printf("[gpu] %.3f ms per lattice step (%.0f MLUPS)%s%s\n", solver.gpuMsPerStep,
					solver.gpuMsPerStep > 0.0 ? (double)lbmGrid.NX * lbmGrid.NY * lbmGrid.NZ / (solver.gpuMsPerStep * 1e3) : 0.0,
					solver.glErrorText.empty() ? "" : "   ", solver.glErrorText.c_str());

				if (hl.uProbe > 0.0) {
					std::printf("[approach] u at x = %d (upstream of the body) = %.4f = %.2f x u_inlet", solver.probeX, hl.uProbe, hl.uProbe / solver.uInlet);
					// With the body present the probe sits inside its upstream disturbance and reads low.
					// Using that to rescale Cd would inflate it. The clean reference is an empty-tunnel run.
					std::printf(emptyTunnel ? "   (empty tunnel: expect within ~0.5%% of u_inlet)"
						: "   (inside the body's own disturbance - do not rescale Cd with it; use emptyTunnel for the clean value)");
					std::printf("\n");
				}

				if (!hl.ok) {
					paused = true;
					std::printf("[SIM] DIVERGED at step %llu: %s. Paused - press R to restart (a smaller omega / u_inlet is more stable).\n",
						(unsigned long long)solver.stepCount,
						hl.nonFinite ? "NaN/Inf in the flow field (first at node listed in [health])"
						: hl.uMax >= 0.6 ? "velocity far above the lattice limit" : "density out of range");
					if (hl.nonFinite)
						std::printf("[SIM] first non-finite node: (%d, %d, %d)\n", hl.nonFiniteAt[0], hl.nonFiniteAt[1], hl.nonFiniteAt[2]);
				}
				else if (solver.RampFinished() && solver.stepCount > 200 && hl.uMax < 0.1 * solver.uInlet)
					std::printf("[SIM] WARNING: the inlet ramp is over but max|u| is tiny - the flow has died out.\n");
				else if (hl.mach() > 0.3)
					std::printf("[SIM] note: local Mach number above 0.3 - compressibility errors are growing.\n");
			}
		}

		glClearColor(0.07f, 0.13f, 0.17f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

		camera.Inputs(window);
		camera.updateMatrix(45.0f, nearPlane, farPlane);

		if (showModel)
		{
			// --- Textured pass ---
			shaderProgram.Activate();

			// Pass Camera Matrix (View + Projection)
			camera.Matrix(shaderProgram, "camMatrix");

			// Setup Model Matrix
			glUniformMatrix4fv(glGetUniformLocation(shaderProgram.ID, "model"), 1, GL_FALSE, glm::value_ptr(modelMatrix));

			// Draw each mesh (textured)
			for (unsigned int i = 0; i < model.mesh_list.size(); i++)
			{
				// 1. Bind texture
				glActiveTexture(GL_TEXTURE0);
				glBindTexture(GL_TEXTURE_2D, model.mesh_list[i].tex_handle);

				// 2. Point "diffuse" uniform to texture unit 0
				glUniform1i(glGetUniformLocation(shaderProgram.ID, "diffuse"), 0);

				// 3. Draw
				glBindVertexArray(model.mesh_list[i].VAO);
				glDrawElements(GL_TRIANGLES, (GLsizei)model.mesh_list[i].vert_indices.size(), GL_UNSIGNED_INT, 0);
			}

			// --- Wireframe overlay pass ---
			glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
			glEnable(GL_POLYGON_OFFSET_FILL);
			glPolygonOffset(1.0f, 1.0f);

			overlayShader.Activate();
			camera.Matrix(overlayShader, "camMatrix");
			for (unsigned int i = 0; i < model.mesh_list.size(); i++)
			{
				glUniformMatrix4fv(glGetUniformLocation(overlayShader.ID, "model"), 1, GL_FALSE, glm::value_ptr(modelMatrix));
				glUniform4f(glGetUniformLocation(overlayShader.ID, "color"), 1.0f, 0.2f, 0.2f, 1.0f);
				glUniform1f(glGetUniformLocation(overlayShader.ID, "pointSize"), 1.0f);

				glBindVertexArray(model.mesh_list[i].VAO);
				glDrawElements(GL_TRIANGLES, (GLsizei)model.mesh_list[i].vert_indices.size(), GL_UNSIGNED_INT, 0);
			}

			glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
			glDisable(GL_POLYGON_OFFSET_FILL);

			// --- Vertex points pass ---
			overlayShader.Activate();
			camera.Matrix(overlayShader, "camMatrix");
			glUniform4f(glGetUniformLocation(overlayShader.ID, "color"), 1.0f, 0.9f, 0.0f, 1.0f);
			glUniform1f(glGetUniformLocation(overlayShader.ID, "pointSize"), 6.0f);

			for (unsigned int i = 0; i < model.mesh_list.size(); i++)
			{
				glUniformMatrix4fv(glGetUniformLocation(overlayShader.ID, "model"), 1, GL_FALSE, glm::value_ptr(modelMatrix));
				glBindVertexArray(model.mesh_list[i].VAO);
				glDrawElements(GL_POINTS, (GLsizei)model.mesh_list[i].vert_indices.size(), GL_UNSIGNED_INT, 0);
			}
		}

		// --- LBM flow visualisation: slice plane + tracers ---
		if (vizEnabled && visInited) {
			vis.DrawParticles(particleShader, camera);   // opaque tracers first ...
			vis.DrawSlice(sliceShader, camera);          // ... then the translucent slice blends over them
		}

		// --- LBM grid lines pass ---
		lbmGrid.Draw(gridShader, camera);

		// Clean up bindings
		glBindVertexArray(0);
		glBindTexture(GL_TEXTURE_2D, 0);

		glfwSwapBuffers(window);
		glfwPollEvents();
	}

	if (!outDir.empty() && solver.HasCd()) {          // keep the Cd history of this run next to its log
		const std::string csv = (outDir / "cd_history.csv").string();
		std::cout << (solver.SaveHistory(csv) ? "[main] wrote " : "[main] could not write ") << csv << std::endl;
	}
	vis.Delete();
	solver.Delete();
	lbmGrid.Delete();
	sliceShader.Delete();
	particleShader.Delete();
	gridShader.Delete();
	shaderProgram.Delete();
	overlayShader.Delete();
	glfwDestroyWindow(window);
	glfwTerminate();
	return 0;
}
