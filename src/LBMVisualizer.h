// ---------------------------------------------------------------------------
// LBMVisualizer.h
// Two ways to look at the running simulation:
//   * a colour-mapped slice plane (speed / pressure / vorticity)   slice.vert/.frag
//   * tracer streaklines: a lattice of fixed seed points behind the inlet emits a new
//     tracer every update, particles are retired when they leave / hit the car / stall
//                                                                  particles.comp
//                                                                  particles.vert/.frag
//
//   LBMVisualizer vis;
//   vis.Init(lbmGrid, voxels, solver.macroSSBO, 0.05f);
//   ...
//   vis.UpdateParticles(vis.tracerSpeed, solver.CurrentInlet());   // after solver.Step()
//   vis.DrawParticles(particleShader, camera);     // draw tracers first,
//   vis.DrawSlice(sliceShader, camera);            // then the translucent slice
// ---------------------------------------------------------------------------
#pragma once

#include <glad/glad.h>
#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "shaderClass.h"
#include "Camera.h"
#include "Voxelizer.h"
#include "LBMGrid.h"

class LBMVisualizer
{
public:
    enum Field { SPEED = 0, PRESSURE = 1, VORTICITY = 2 };

    bool  showSlice     = true;
    bool  showParticles = true;
    int   field         = SPEED;
    int   sliceAxis     = 2;        // 0 = x, 1 = y, 2 = z
    int   sliceCell     = 0;        // node index along sliceAxis
    float sliceAlpha    = 0.8f;
    float pointSize     = 3.0f;
    float tracerSpeed   = 40.0f;    // lattice steps of flow time the tracers advance per frame (1 step = true speed)
    float killFrac      = 0.05f;    // tracers slower than this fraction of the inlet speed are retired

    static const char* FieldName(int f)
    {
        return f == SPEED ? "speed" : f == PRESSURE ? "pressure (rho-1)" : "vorticity";
    }

    // targetSeeds : approximate number of seed points (streaklines)
    // poolFrames  : tracer lifetime budget in frames; pool size = seeds * poolFrames
    bool Init(const LBMGrid& grid, const VoxelResult& vox, GLuint macroBuffer, float uRefIn,
              int targetSeeds = 400, int poolFrames = 600, const std::string& advectPath = "shaders/particles.comp")
    {
        using namespace lbm_detail;
        Delete();
        if (!grid.flagSSBO || !macroBuffer) { std::cerr << "[LBMVisualizer] solver/grid not ready\n"; return false; }

        NX = grid.NX; NY = grid.NY; NZ = grid.NZ;
        gridToWorld = grid.gridToWorld;
        flagBuf = grid.flagSSBO;
        macroBuf = macroBuffer;
        uRef = uRefIn;

        // bounding box of the car (solid voxels of the mask) -> slice centre + seed box
        const int N[3] = { NX, NY, NZ };
        int mn[3] = { INT_MAX, INT_MAX, INT_MAX }, mx[3] = { -1, -1, -1 };
        for (int z = 0; z < NZ; ++z)
            for (int y = 0; y < NY; ++y)
                for (int x = 0; x < NX; ++x)
                    if (vox.mask[((size_t)z * NY + y) * NX + x]) {
                        mn[0] = std::min(mn[0], x); mx[0] = std::max(mx[0], x);
                        mn[1] = std::min(mn[1], y); mx[1] = std::max(mx[1], y);
                        mn[2] = std::min(mn[2], z); mx[2] = std::max(mx[2], z);
                    }
        const bool hasCar = mx[0] >= 0;
        for (int k = 0; k < 3; ++k)
            carMid[k] = hasCar ? (mn[k] + mx[k]) / 2 : N[k] / 2;

        // seed rectangle (y,z) around the car, on a plane just behind the inlet
        seedX = 3.0f;
        float lo[3] = { 0, 3.0f, 3.0f }, hi[3] = { 0, (float)(NY - 4), (float)(NZ - 4) };
        if (hasCar) {
            for (int k = 1; k <= 2; ++k) {
                const float pad = std::max(2.0f, 0.15f * (float)(mx[k] - mn[k]));
                lo[k] = std::max(3.0f, (float)mn[k] - pad);
                hi[k] = std::min((float)(N[k] - 4), (float)mx[k] + pad);
            }
        }
        seedMin = glm::vec2(lo[1], lo[2]);
        seedMax = glm::vec2(hi[1], hi[2]);
        const float ry = std::max(1.0f, hi[1] - lo[1]), rz = std::max(1.0f, hi[2] - lo[2]);
        const float spacing = std::sqrt(ry * rz / (float)std::max(4, targetSeeds));
        seedCountY = std::clamp((int)std::lround(ry / spacing), 2, 64);
        seedCountZ = std::clamp((int)std::lround(rz / spacing), 2, 64);
        nParticles = seedCountY * seedCountZ * std::max(50, poolFrames);

        sliceCell = carMid[sliceAxis];

        // advection program + particle pool (vec4: x, y, z, speed), all slots start dead (w = -1)
        progAdvect = buildComputeProgram(advectPath);
        if (!progAdvect) return false;

        std::vector<glm::vec4> init((size_t)nParticles, glm::vec4(0.0f, 0.0f, 0.0f, -1.0f));
        particleSSBO = createSSBO(5, init.size() * sizeof(glm::vec4), init.data());

        const GLuint zeroU = 0;
        emitSSBO = createSSBO(7, sizeof(GLuint), &zeroU);

        std::cout << "[LBMVisualizer] " << seedCountY << "x" << seedCountZ << " seed lattice, "
                  << nParticles << " tracer slots\n";

        glGenVertexArrays(1, &particleVAO);
        glBindVertexArray(particleVAO);
        glBindBuffer(GL_ARRAY_BUFFER, particleSSBO);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(glm::vec4), (void*)0);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glBindVertexArray(0);

        glGenVertexArrays(1, &emptyVAO);       // core profile needs a VAO for attribute-less draws
        return true;
    }

    // Emits new tracers and advects the live ones. Call once per frame after solver.Step().
    //   advectSteps = flow time to advance, in lattice steps (normally tracerSpeed)
    //   uNow        = current inlet velocity (solver.CurrentInlet())
    void UpdateParticles(float advectSteps, float uNow)
    {
        if (!progAdvect) return;
        glUseProgram(progAdvect);
        glUniform1i(glGetUniformLocation(progAdvect, "NX"), NX);
        glUniform1i(glGetUniformLocation(progAdvect, "NY"), NY);
        glUniform1i(glGetUniformLocation(progAdvect, "NZ"), NZ);
        glUniform1ui(glGetUniformLocation(progAdvect, "numParticles"), (GLuint)nParticles);
        glUniform1f(glGetUniformLocation(progAdvect, "dt"), advectSteps);
        glUniform1ui(glGetUniformLocation(progAdvect, "frame"), frameCounter++);
        glUniform1f(glGetUniformLocation(progAdvect, "uNow"), uNow);
        glUniform1f(glGetUniformLocation(progAdvect, "killFrac"), killFrac);
        glUniform1f(glGetUniformLocation(progAdvect, "seedX"), seedX);
        glUniform2fv(glGetUniformLocation(progAdvect, "seedMinYZ"), 1, glm::value_ptr(seedMin));
        glUniform2fv(glGetUniformLocation(progAdvect, "seedMaxYZ"), 1, glm::value_ptr(seedMax));
        glUniform2i(glGetUniformLocation(progAdvect, "seedCount"), seedCountY, seedCountZ);

        const GLuint zeroU = 0;                                   // reset the emission counter
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, emitSSBO);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &zeroU);

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, flagBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, macroBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, particleSSBO);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, emitSSBO);
        glDispatchCompute((GLuint)((nParticles + 255) / 256), 1, 1);
        glMemoryBarrier(GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        glUseProgram(0);
    }

    // sliceShader = Shader("slice.vert", "slice.frag")
    void DrawSlice(Shader& sliceShader, Camera& camera)
    {
        using namespace lbm_detail;
        if (!showSlice || !macroBuf) return;

        sliceShader.Activate();
        camera.Matrix(sliceShader, "camMatrix");
        glUniformMatrix4fv(glGetUniformLocation(sliceShader.ID, "model"), 1, GL_FALSE, glm::value_ptr(gridToWorld));
        setInt(sliceShader.ID, "NX", NX);
        setInt(sliceShader.ID, "NY", NY);
        setInt(sliceShader.ID, "NZ", NZ);
        setInt(sliceShader.ID, "axis", sliceAxis);
        setFloat(sliceShader.ID, "slicePos", (float)sliceCell);
        setInt(sliceShader.ID, "mode", field);
        setFloat(sliceShader.ID, "uRef", uRef);
        setFloat(sliceShader.ID, "rhoRange", 4.0f * uRef * uRef);     // ~ 3 x dynamic pressure
        setFloat(sliceShader.ID, "vortRange", 0.2f * uRef);
        setFloat(sliceShader.ID, "alpha", sliceAlpha);

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, flagBuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, macroBuf);

        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glDepthMask(GL_FALSE);               // translucent: depth-tested against the car / tracers, but doesn't hide them
        glBindVertexArray(emptyVAO);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glBindVertexArray(0);
        glDepthMask(GL_TRUE);
    }

    // particleShader = Shader("particles.vert", "particles.frag")
    void DrawParticles(Shader& particleShader, Camera& camera)
    {
        using namespace lbm_detail;
        if (!showParticles || !particleSSBO) return;

        particleShader.Activate();
        camera.Matrix(particleShader, "camMatrix");
        glUniformMatrix4fv(glGetUniformLocation(particleShader.ID, "model"), 1, GL_FALSE, glm::value_ptr(gridToWorld));
        setFloat(particleShader.ID, "pointSize", pointSize);
        setFloat(particleShader.ID, "uRef", uRef);

        glBindVertexArray(particleVAO);
        glDrawArrays(GL_POINTS, 0, nParticles);
        glBindVertexArray(0);
    }

    void CycleField() { field = (field + 1) % 3; }

    void CycleAxis()
    {
        sliceAxis = (sliceAxis + 1) % 3;
        sliceCell = carMid[sliceAxis];
    }

    void MoveSlice(int d)
    {
        const int N[3] = { NX, NY, NZ };
        sliceCell = std::clamp(sliceCell + d, 0, std::max(0, N[sliceAxis] - 1));
    }

    void Delete()
    {
        if (progAdvect)    glDeleteProgram(progAdvect);
        if (particleSSBO)  glDeleteBuffers(1, &particleSSBO);
        if (emitSSBO)      glDeleteBuffers(1, &emitSSBO);
        if (particleVAO)   glDeleteVertexArrays(1, &particleVAO);
        if (emptyVAO)      glDeleteVertexArrays(1, &emptyVAO);
        progAdvect = particleSSBO = emitSSBO = particleVAO = emptyVAO = 0;
        macroBuf = flagBuf = 0;
    }

private:
    int NX = 0, NY = 0, NZ = 0;
    glm::mat4 gridToWorld = glm::mat4(1.0f);
    GLuint flagBuf = 0, macroBuf = 0;
    GLuint progAdvect = 0, particleSSBO = 0, emitSSBO = 0, particleVAO = 0, emptyVAO = 0;
    int    nParticles = 0;
    int    carMid[3] = { 0, 0, 0 };
    glm::vec2 seedMin{ 0.0f }, seedMax{ 0.0f };
    float  seedX = 3.0f;
    int    seedCountY = 2, seedCountZ = 2;
    float  uRef = 0.05f;
    GLuint frameCounter = 0;
};
