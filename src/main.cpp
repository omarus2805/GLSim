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
#include <cstdio>
#include <algorithm>

const unsigned int width = 800;
const unsigned int height = 800;

int main()
{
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

	// Generates Shader object using shaders default.vert and default.frag
	Shader shaderProgram("shaders/default.vert", "shaders/default.frag");

	// Overlay shader used for wireframe and points (solid color)
	Shader overlayShader("shaders/overlay.vert", "shaders/overlay.frag");

	// Shader that draws the lattice lines straight from the GPU flag buffer
	Shader gridShader("shaders/gridlines.vert", "shaders/gridlines.frag");

	// Slice plane (speed / pressure / vorticity) and tracer particles
	Shader sliceShader("shaders/slice.vert", "shaders/slice.frag");
	Shader particleShader("shaders/particles.vert", "shaders/particles.frag");

	// Take care of all the light related things
	glm::vec4 lightColor = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);
	glm::vec3 lightPos = glm::vec3(0.5f, 0.5f, 0.5f);

	shaderProgram.Activate();
	glUniform4f(glGetUniformLocation(shaderProgram.ID, "lightColor"), lightColor.x, lightColor.y, lightColor.z, lightColor.w);
	glUniform3f(glGetUniformLocation(shaderProgram.ID, "lightPos"), lightPos.x, lightPos.y, lightPos.z);

	glEnable(GL_DEPTH_TEST);
	Camera camera(width, height, glm::vec3(0.0f, 0.5f, 3.0f));

	// Allow setting point size in vertex shader
	glEnable(GL_PROGRAM_POINT_SIZE);
	// Optional: make lines a bit thicker
	glLineWidth(1.5f);

	// Path logic for loading the model
	fs::path parent = fs::current_path().parent_path();
	fs::path modelRel = "OpenGLTest/models/car/car.fbx";
	fs::path fullPath = (parent / modelRel).make_preferred();

	Model model(fullPath.string().c_str());
	glEnable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

	// Model matrix (moved out of the loop so the voxelizer uses the same transform)
	glm::mat4 modelMatrix = glm::mat4(1.0f);

	// ------------------------------------------------------------------
	// GPU-Accelerated LBM Grid Build
	//   1. Voxelize the car mesh on the GPU using geometry shaders -> solid mask
	//   2. Dispatch gridgen.comp -> flags + equilibrium populations on the GPU
	// ------------------------------------------------------------------
	// ------------------------------------------------------------------
	// RUN PRESETS - change ONE number (presetIndex); everything else follows from it.
	//   0  sphere, Re ~ 7     validation: reference Cd ~ 5.45   (point the model path above at a sphere mesh)
	//   1  sphere, Re ~ 20    validation: reference Cd ~ 2.69   (same; Turton-Levenspiel 2.687. Schiller-Naumann gives 2.60)
	//                         Presets 0 and 1 run pure MRT with the "magic" wall rates (no LES, wall at the halfway point).
	//   2  car, preview       Re ~ 77  balanced, stable          (default)
	//   3  car, higher Re     Re ~ 170 omega 1.8, less stable - go back to 2 if "[SIM] STOP" appears
	//   4  sphere, Re ~ 100   validation: reference Cd ~ 1.09 (24 cells, ~7M nodes). Uses the regularized collision.
	//   5  car, LES           nominal Re ~ 1300 (omega 1.97), EXPERIMENTAL: needs the regularized + Smagorinsky
	//                         collision (solver default). Plain BGK diverges here; press O to compare.
	//   6  sphere, Re ~ 20    SAME as 1 but a bigger tunnel (5 body lengths up/side/above, floor gap 100): isolates domain effects
	//   7-10 sphere, Re ~ 20  resolution study: 16, 24, 32, 40 cells across (omega rescaled so Re stays 20). Plot the Cd error against 1/D.
	// Re is based on the body length in cells (carCells+1): Re = u_inlet * length / nu,  nu = (1/omega - 0.5)/3
	// (check the [LBMSolver] body: line - the voxel body spans carCells+1 nodes; if not, recompute omega = 1/(3*u*L/Re + 0.5))
	// ------------------------------------------------------------------
	struct RunPreset {
		const char* name;
		int   carCells;                              // cells along the body's longest dimension
		float upstream, downstream, side, above;     // margins, in body lengths
		int   groundGap;                             // cells between the body and the floor
		int   slipMask;                              // 1 floor, 2 ceiling, 4/8 sides free-slip; 15 = all, 14 = all but the floor
		float omega;                                 // 1/tau
		int   rampSteps, avgWindowSteps, stepsPerFrame;
		int    collision = -1;                       // -1 keep the solver default; 3 = pure MRT + magic wall rates (laminar validation)
		double cdRef     = 0.0;                      // reference Cd for the [ref] console line (0 = none)
	};
	static const RunPreset kPresets[] = {
		//  name                 cells  up    down  side  above gap slip  omega     ramp  avg   steps/frame
		{ "sphere Re~7",           20, 3.0f, 6.0f, 3.0f, 3.0f,  60, 15, 1.0526f, 2000, 2000, 10,  3, 5.45 },
		{ "sphere Re~20",          20, 3.0f, 6.0f, 3.0f, 3.0f,  60, 15, 1.5209f, 2000, 2000, 10,  3, 2.69 },
		{ "car preview Re~77",     64, 1.5f, 3.0f, 1.0f, 1.0f,   2, 14, 1.6000f, 2000, 3000, 10 },
		{ "car higher Re~170",     64, 1.5f, 3.0f, 1.0f, 1.0f,   3, 14, 1.8000f, 3000, 3000, 10 },
		{ "sphere Re~100",         24, 3.0f, 6.0f, 3.0f, 3.0f,  72, 15, 1.8605f, 2500, 2500, 10, -1, 1.09 },
		{ "car LES Re~1300 (exp.)",64, 1.5f, 3.0f, 1.0f, 1.0f,   3, 14, 1.9700f, 3000, 4000, 10 },
		// 6: domain test - groundGap must equal 'above' in cells (5 x 20 = 100) or the sphere is off-centre
		{ "sphere Re~20 big box",  20, 5.0f, 6.0f, 5.0f, 5.0f, 100, 15, 1.5209f, 2000, 2000, 10,  3, 2.69 },
		// 7-10: resolution study at Re = 20 (nu = u * (carCells+1) / 20; omega = 1 / (3 nu + 0.5)); margins in body lengths, gap = 3 x carCells
		{ "sphere Re~20 16 cells", 16, 3.0f, 6.0f, 3.0f, 3.0f,  48, 15, 1.5936f, 2000, 2000, 10,  3, 2.69 },
		{ "sphere Re~20 24 cells", 24, 3.0f, 6.0f, 3.0f, 3.0f,  72, 15, 1.4545f, 3000, 3000, 10,  3, 2.69 },
		{ "sphere Re~20 32 cells", 32, 3.0f, 6.0f, 3.0f, 3.0f,  96, 15, 1.3378f, 4000, 4000, 10,  3, 2.69 },
		{ "sphere Re~20 40 cells", 40, 3.0f, 6.0f, 3.0f, 3.0f, 120, 15, 1.2384f, 5000, 5000, 10,  3, 2.69 },
	};
	const int presetIndex = 5;
	const RunPreset& P = kPresets[presetIndex];
	std::cout << "[preset] " << presetIndex << ": " << P.name << std::endl;

	GPUVoxelizeParams voxParams;
	voxParams.carCells       = P.carCells;
	voxParams.upstream       = P.upstream;
	voxParams.downstream     = P.downstream;
	voxParams.side           = P.side;
	voxParams.above          = P.above;
	voxParams.groundGapCells = P.groundGap;

	// GPU memory budget for the flow solver. The in-place solver needs about 96 B per node
	// (populations 76 + flags 4 + moments 16); the grid is coarsened automatically if it would not fit.
	// Rough guide: 4096 MB -> ~35M nodes, 8192 MB -> ~70M, 16384 MB -> ~140M.
	// Keep ~25% of your VRAM free for rendering, the voxelizer's temporary texture and the tracers.
	const size_t vramBudgetMB = 4096;
	voxParams.maxNodes = (size_t)((double)vramBudgetMB * 1.0e6 / 115.0);

	VoxelResult voxels = voxelizeModelGPU(model, modelMatrix, voxParams);

	// Fill the inside of the body (cabin, engine bay) when the mesh has holes and the flood fill could not seal it: leaked flow in there
	// puts forces on inner walls that do not belong to the car's drag. Prints 0 for a sphere or a watertight body.
	const bool sealBodyCavities = true;
	if (voxels.valid() && sealBodyCavities) {
		const size_t sealed = fillShadowedCavities(voxels.mask, voxels.NX, voxels.NY, voxels.NZ);
		std::cout << "[Voxelizer] sealed " << sealed << " fluid voxels inside the body (open along no axis)\n";
	}

	// Close one-cell slots in the voxelised body (grilles, panel gaps, wheel arches): a single fluid cell between two bounce-back
	// walls cannot carry a resolved flow and is a common origin of negative populations at high Re. Prints 0 for a sphere.
	const int closeGapPasses = 2;      // 0 = off; 1 closes 1-cell slots, 2 also 2-cell slots
	if (voxels.valid() && closeGapPasses > 0) {
		const size_t added = closeThinFluidGaps(voxels.mask, voxels.NX, voxels.NY, voxels.NZ, closeGapPasses);
		std::cout << "[Voxelizer] closed " << added << " fluid voxels inside thin slots of the body\n";
	}

	// Lattice-unit inlet velocity (keep well below ~0.1 for low Mach number)
	const float uInlet = 0.05f;

	// true  = the whole tunnel starts in uniform flow at uInlet and the inlet is NOT ramped. Starting at rest and ramping
	//         the inlet has to accelerate the whole column of fluid, which launches a pressure wave that rings between
	//         inlet and outlet (period ~ 4 NX / c_s steps) and swamps Cd. false = old behaviour (rest + smootherstep ramp).
	const bool uniformStart = true;

	// true = build the SAME tunnel without the body. Use it once to read the clean approach velocity
	// ([approach] line) that the body would see; Cd is meaningless in this mode.
	const bool emptyTunnel = false;

	// Free-slip domain walls (bit mask): 1 floor, 2 ceiling, 4 side z=0, 8 side z=NZ-1; 0 = all no-slip.
	//   0  : closed no-slip tunnel (default; strong wall boundary layers at low Re)
	//   14 : free-slip ceiling + sides, no-slip floor  (open-road style, good for the car)
	//   15 : everything free-slip                      (sphere / body validation in a centred box)
	const int slipMask = P.slipMask;     // from the preset

	LBMGrid        lbmGrid;
	LBMSolver      solver;
	LBMVisualizer  vis;

	// (Re)builds grid flags + equilibrium populations, then the solver and visualizer on top of them.
	auto buildSimulation = [&]() {
		vis.Delete();
		solver.Delete();
		VoxelResult gridVox = voxels;
		if (emptyTunnel) std::fill(gridVox.mask.begin(), gridVox.mask.end(), 0u);
		if (!lbmGrid.Build(gridVox, uniformStart ? uInlet : 0.0f, "shaders/gridgen.comp")) {   // 0: start at rest, the solver ramps u_inlet up
			std::cout << "LBM grid could not be built (is gridgen.comp next to the executable?)" << std::endl;
			return;
		}
		if (!solver.Init(lbmGrid, uInlet, "shaders/lbm_step.comp", uniformStart ? uInlet : 0.0f)) {
			std::cout << "LBM solver could not be started (is lbm_step.comp next to the executable?)" << std::endl;
			return;
		}
		solver.slipMask       = slipMask;
		solver.omega          = P.omega;
		if (P.collision >= 0) {
			solver.collisionMode = P.collision;
			if (P.collision == 3) {
				solver.smagorinskyCs = 0.0f;    // no LES on a laminar case (mode 3 with Cs = 0 is pure MRT)
				solver.mrtMagic      = true;    // s_q = s_m = 8(2-omega)/(8-omega): wall at the halfway point for any viscosity
			}
		}
		solver.rampSteps      = uniformStart ? 0 : P.rampSteps;
		solver.avgWindowSteps = P.avgWindowSteps;
		solver.SetBody(voxels);             // frontal area for Cd / Cl / Cs
		if (!vis.Init(lbmGrid, voxels, solver.macroSSBO, uInlet, 400, 600, "shaders/particles.comp"))
			std::cout << "Visualizer could not be started (is particles.comp next to the executable?)" << std::endl;
	};
	buildSimulation();

	lbmGrid.visible = false;            // the slice + tracers replace the lattice lines (G toggles them)

	bool showModel = true;
	bool paused = false;
	int  stepsPerFrame = P.stepsPerFrame;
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

		if (deltaTime > 0.25f) {
			deltaTime = 0.25f;
		}

		// Controls
		//   G grid lines | I interior lines | [ ] line stride | M show/hide car
		//   P pause | N single step (paused) | R restart simulation
		//   V field (speed/pressure/vorticity) | C slice on/off | X slice axis | , . move slice
		//   T tracers on/off | PageUp/PageDown steps per frame | - = omega | O cycle collision (BGK, BGK+Smag, regularized, MRT) | B sponge on/off | K save Cd history (cd_history.csv)
		if (keyHit(GLFW_KEY_G))             lbmGrid.visible = !lbmGrid.visible;
		if (keyHit(GLFW_KEY_I))             lbmGrid.showInterior = !lbmGrid.showInterior;
		if (keyHit(GLFW_KEY_M))             showModel = !showModel;
		if (keyHit(GLFW_KEY_LEFT_BRACKET))  lbmGrid.stride = std::max(1, lbmGrid.stride - 1);
		if (keyHit(GLFW_KEY_RIGHT_BRACKET)) lbmGrid.stride = std::min(32, lbmGrid.stride + 1);

		if (keyHit(GLFW_KEY_P))             paused = !paused;
		if (keyHit(GLFW_KEY_R))             buildSimulation();
		if (keyHit(GLFW_KEY_V))             vis.CycleField();
		if (keyHit(GLFW_KEY_C))             vis.showSlice = !vis.showSlice;
		if (keyHit(GLFW_KEY_X))             vis.CycleAxis();
		if (keyHit(GLFW_KEY_T))             vis.showParticles = !vis.showParticles;   // off = tracers are neither drawn nor simulated
		if (keyHit(GLFW_KEY_K))             std::cout << (solver.SaveHistory("cd_history.csv")
		                                      ? "[main] wrote cd_history.csv\n" : "[main] could not write cd_history.csv\n");
		if (keyHeld(GLFW_KEY_COMMA))        vis.MoveSlice(-1);
		if (keyHeld(GLFW_KEY_PERIOD))       vis.MoveSlice(+1);
		if (keyHit(GLFW_KEY_PAGE_UP))       stepsPerFrame = std::min(64, stepsPerFrame + 1);
		if (keyHit(GLFW_KEY_PAGE_DOWN))     stepsPerFrame = std::max(1, stepsPerFrame - 1);
		if (keyHit(GLFW_KEY_EQUAL))         solver.omega = std::min(solver.collisionMode > 0 ? 1.99f : 1.95f, solver.omega + 0.05f);
		if (keyHit(GLFW_KEY_O))             { solver.collisionMode = (solver.collisionMode + 1) % 4;
		                                      std::printf("[solver] collision mode %d: %s\n", solver.collisionMode, LBMSolver::CollisionName(solver.collisionMode));
		                                      if (solver.collisionMode == 3)
		                                          std::printf("[solver] MRT ghost rates: bulk %.2f eps %.2f q %.2f pi %.2f m %.2f (bulk viscosity %.5f)\n",
		                                                      solver.mrtRateBulk, solver.mrtRateEps, solver.mrtRateQ, solver.mrtRatePi, solver.mrtRateM,
		                                                      solver.BulkViscosityMRT()); }
		if (keyHit(GLFW_KEY_B))             { solver.spongeCells = solver.spongeCells > 0 ? 0 : 40;
		                                      std::printf("[solver] acoustic sponge %s (%d cells, rate %.2f)\n", solver.spongeCells > 0 ? "ON" : "OFF", solver.spongeCells, solver.spongeRate); }
		if (keyHit(GLFW_KEY_MINUS))         solver.omega = std::max(0.55f, solver.omega - 0.05f);

		// ---- advance the simulation ----
		{
			int n = paused ? 0 : stepsPerFrame;
			if (paused && keyHit(GLFW_KEY_N)) n = 1;
			if (n > 0 && solver.Ready()) {
				solver.Step(n);
				// tracers advance by a fixed amount per frame (independent of steps/frame)
				if (vis.showParticles)
					vis.UpdateParticles(vis.tracerSpeed * (float)n / (float)stepsPerFrame, solver.CurrentInlet());
			}
		}

		// a bad force read-back is a hard stop (never a silent zero): pause and say exactly what is wrong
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

		// window title: status line (+ Cd once the inlet ramp is over) and a console report every 2 s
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
				LBMVisualizer::FieldName(vis.field), paused ? " | PAUSED" : "");
			glfwSetWindowTitle(window, title);
			lastTitleTime = currentFrame;
			lastTitleSteps = solver.stepCount;

			// console report + divergence check every 2 s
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

				if (solver.HasCd() && P.cdRef > 0.0 && !emptyTunnel)
					std::printf("[ref] Cd(avg) %.4f vs reference %.3f: %+.1f%%   window drift %+.2f%%, spread %.1f%%  %s\n",
						solver.CdAvg(), P.cdRef, 100.0 * (solver.CdAvg() / P.cdRef - 1.0), 100.0 * solver.CdDrift(), 100.0 * solver.CdSpread(),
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
					// With the body present the probe sits inside its upstream disturbance and reads low, which would INFLATE a
					// Cd based on it. The clean reference is an empty-tunnel run (emptyTunnel = true): there it should read ~u_inlet.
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
		vis.DrawParticles(particleShader, camera);   // opaque tracers first ...
		vis.DrawSlice(sliceShader, camera);          // ... then the translucent slice blends over them

		// --- LBM grid lines pass ---
		lbmGrid.Draw(gridShader, camera);

		// Clean up bindings
		glBindVertexArray(0);
		glBindTexture(GL_TEXTURE_2D, 0);

		glfwSwapBuffers(window);
		glfwPollEvents();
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