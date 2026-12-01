// ---------------------------------------------------------------------------
// LBMGrid.h
// Runs gridgen.comp on the GPU (flags + equilibrium populations) and draws the
// resulting lattice lines inside your existing render loop.
//
//   LBMGrid grid;
//   grid.Build(voxelResult, 0.05f);            // once, after the model is loaded
//   ...
//   grid.Draw(gridShader, camera);             // every frame
//   ...
//   grid.Delete();                             // before glfwTerminate()
//
// Buffers stay alive on the GPU after Build(), so your solver can reuse them:
//   grid.flagSSBO (binding 1, 4 B/node), grid.fSSBO (binding 2, 76 B/node: the in-place,
//   struct-of-arrays population array f[direction * nNodes + node]), grid.interiorSSBO (binding 8,
//   1 bit/node: "not solid and all 18 neighbours inside the domain and not solid", built by classify.comp
//   right after gridgen.comp; lets lbm_step.comp skip its per-link classification for most nodes).
//   The solid mask (binding 0) is only needed to generate the flags and is freed again.
// ---------------------------------------------------------------------------
#pragma once

#include <glad/glad.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <climits>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "shaderClass.h"
#include "Camera.h"
#include "Voxelizer.h"

namespace lbm_detail {

inline bool readFile(const std::string& path, std::string& out)
{
    std::ifstream f(path);
    if (!f) return false;
    std::stringstream ss; ss << f.rdbuf();
    out = ss.str();
    return true;
}

inline GLuint buildComputeProgram(const std::string& path)
{
    std::string src;
    if (!readFile(path, src)) { std::cerr << "[LBMGrid] cannot open " << path << '\n'; return 0; }
    const char* csrc = src.c_str();

    GLuint sh = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(sh, 1, &csrc, nullptr);
    glCompileShader(sh);
    GLint ok = 0; glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096]; glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
        std::cerr << "[LBMGrid] compute shader compile error:\n" << log << '\n';
        glDeleteShader(sh);
        return 0;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, sh);
    glLinkProgram(prog);
    glDeleteShader(sh);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096]; glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
        std::cerr << "[LBMGrid] compute program link error:\n" << log << '\n';
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

inline GLuint createSSBO(GLuint binding, size_t bytes, const void* data = nullptr)
{
    GLuint buf = 0;
    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)bytes, data, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding, buf);
    return buf;
}

inline void setInt  (GLuint p, const char* n, int v)   { glUniform1i(glGetUniformLocation(p, n), v); }
inline void setFloat(GLuint p, const char* n, float v) { glUniform1f(glGetUniformLocation(p, n), v); }

} // namespace lbm_detail

class LBMGrid
{
public:
    // lattice size and placement in the world
    int       NX = 0, NY = 0, NZ = 0;
    glm::mat4 gridToWorld = glm::mat4(1.0f);

    // GPU buffers (bindings match gridgen.comp / lbm_step.comp)
    GLuint solidSSBO = 0, flagSSBO = 0, fSSBO = 0, interiorSSBO = 0;

    // display settings (change at runtime)
    bool  visible       = true;
    bool  showInterior  = false;   // false: only lines touching inlet/outlet/wall/body
    int   stride        = 1;       // draw every n-th lattice line
    float interiorAlpha = 0.12f;

    // ------------------------------------------------------------------
    // Dispatches gridgen.comp. Call once, after the GL context exists.
    // ------------------------------------------------------------------
    bool Build(const VoxelResult& vox, float u_inlet,
               const std::string& computeShaderPath = "shaders/gridgen.comp",
               bool printStats = true,
               const std::string& classifyShaderPath = "shaders/classify.comp")
    {
        using namespace lbm_detail;
        if (!vox.valid()) { std::cerr << "[LBMGrid] empty voxel result\n"; return false; }

        const size_t nNodes = (size_t)vox.NX * vox.NY * vox.NZ;
        if (nNodes * 6 > (size_t)INT_MAX) { std::cerr << "[LBMGrid] grid too large to draw\n"; return false; }
        if (nNodes * 19 > (size_t)INT_MAX) {
            std::cerr << "[LBMGrid] " << nNodes << " nodes: the 32-bit population index (19 x nodes) would overflow; "
                         "the limit is " << (size_t)INT_MAX / 19 << " nodes\n";
            return false;
        }
        {   // one population array must fit in a single SSBO
            GLint64 maxBlock = 0;
            glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &maxBlock);
            const size_t fBytes = nNodes * 19 * sizeof(float);
            if (maxBlock > 0 && fBytes > (size_t)maxBlock) {
                std::cerr << "[LBMGrid] the population array needs " << fBytes / (1024 * 1024) << " MB but this driver's "
                             "GL_MAX_SHADER_STORAGE_BLOCK_SIZE is " << (size_t)maxBlock / (1024 * 1024)
                          << " MB: lower carCells / maxNodes (about " << (size_t)maxBlock / (19 * sizeof(float)) << " nodes max)\n";
                return false;
            }
        }

        GLuint prog = buildComputeProgram(computeShaderPath);
        if (!prog) return false;
        GLuint classProg = buildComputeProgram(classifyShaderPath);      // interior-node mask for the solver's fast path
        if (!classProg) { glDeleteProgram(prog); return false; }
        const size_t nWords = (nNodes + 31) / 32;                        // 1 bit per node

        Delete();
        NX = vox.NX; NY = vox.NY; NZ = vox.NZ;
        gridToWorld = vox.gridToWorld();

        // SSBOs - binding numbers match gridgen.comp / lbm_step.comp
        solidSSBO = createSSBO(0, nNodes * sizeof(uint32_t), vox.mask.data());   // is_solid (freed below)
        flagSSBO  = createSSBO(1, nNodes * sizeof(uint32_t));                    // flags
        fSSBO     = createSSBO(2, nNodes * 19 * sizeof(float));                  // populations, in place, SoA

        // dispatch the compute shader
        glUseProgram(prog);
        setInt  (prog, "NX", NX);
        setInt  (prog, "NY", NY);
        setInt  (prog, "NZ", NZ);
        setFloat(prog, "u_inlet", u_inlet);
        glDispatchCompute((GLuint)((NX + 7) / 8), (GLuint)((NY + 7) / 8), (GLuint)((NZ + 7) / 8));
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        glDeleteProgram(prog);
        glUseProgram(0);
        glDeleteBuffers(1, &solidSSBO);                     // the mask has done its job (saves 4 B/node)
        solidSSBO = 0;

        {   // interior-node bitset: needs the final flags (gridgen has finished, see the barrier above).
            // Every word is written by exactly one thread, so the buffer needs no clearing.
            interiorSSBO = createSSBO(8, nWords * sizeof(uint32_t));
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, flagSSBO);
            glUseProgram(classProg);
            setInt(classProg, "NX", NX);
            setInt(classProg, "NY", NY);
            setInt(classProg, "NZ", NZ);
            setInt(classProg, "nNodes", (int)nNodes);
            glDispatchCompute((GLuint)((nWords + 127) / 128), 1, 1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
            glDeleteProgram(classProg);
            glUseProgram(0);
        }

        if (printStats) {                                   // one-time read-back to check the result
            std::vector<uint32_t> flags(nNodes);
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, flagSSBO);
            glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(nNodes * sizeof(uint32_t)), flags.data());
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
            size_t cnt[4] = {0, 0, 0, 0};
            for (uint32_t f : flags) if (f < 4) ++cnt[f];

            std::vector<uint32_t> words(nWords);
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, interiorSSBO);
            glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(nWords * sizeof(uint32_t)), words.data());
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
            size_t nInterior = 0;
            for (uint32_t w : words) {                       // popcount
                w = w - ((w >> 1) & 0x55555555u);
                w = (w & 0x33333333u) + ((w >> 2) & 0x33333333u);
                nInterior += (((w + (w >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
            }
            const size_t nLive = cnt[0] + cnt[1] + cnt[2];
            std::cout << "[LBMGrid] " << NX << "x" << NY << "x" << NZ << " built on GPU (dx = " << vox.dx
                      << "): fluid=" << cnt[0] << " inlet=" << cnt[1]
                      << " outlet=" << cnt[2] << " solid=" << cnt[3] << '\n'
                      << "[LBMGrid] GPU memory: " << (nNodes * (19 * sizeof(float) + sizeof(uint32_t))) / (1024 * 1024)
                      << " MB (populations + flags; the solver adds 16 B/node for the moments)\n"
                      << "[LBMGrid] interior nodes (solver fast path): " << nInterior << " of " << nLive << " non-solid ("
                      << (nLive ? (int)(1000.0 * nInterior / nLive + 0.5) / 10.0 : 0.0) << "%), mask "
                      << (nWords * sizeof(uint32_t)) / 1024 << " KB\n";
        }

        glGenVertexArrays(1, &vao);                         // core profile needs a VAO even with no attributes
        vertexCount = (GLsizei)(nNodes * 6);                // 3 segments per node, 2 vertices each
        return true;
    }

    // ------------------------------------------------------------------
    // Draws the grid lines. gridShader = Shader("gridlines.vert", "gridlines.frag")
    // ------------------------------------------------------------------
    void Draw(Shader& gridShader, Camera& camera)
    {
        using namespace lbm_detail;
        if (!visible || !flagSSBO) return;

        gridShader.Activate();
        camera.Matrix(gridShader, "camMatrix");
        glUniformMatrix4fv(glGetUniformLocation(gridShader.ID, "model"), 1, GL_FALSE, glm::value_ptr(gridToWorld));
        setInt  (gridShader.ID, "NX", NX);
        setInt  (gridShader.ID, "NY", NY);
        setInt  (gridShader.ID, "NZ", NZ);
        setInt  (gridShader.ID, "stride", stride);
        setInt  (gridShader.ID, "showInterior", showInterior ? 1 : 0);
        setFloat(gridShader.ID, "interiorAlpha", interiorAlpha);

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, flagSSBO);   // flags written by the compute shader

        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glDepthMask(GL_FALSE);                                      // lines don't hide each other, but are hidden by the car
        glBindVertexArray(vao);
        glDrawArrays(GL_LINES, 0, vertexCount);
        glBindVertexArray(0);
        glDepthMask(GL_TRUE);
    }

    void Delete()
    {
        GLuint bufs[4] = {solidSSBO, flagSSBO, fSSBO, interiorSSBO};
        for (GLuint b : bufs) if (b) glDeleteBuffers(1, &b);
        solidSSBO = flagSSBO = fSSBO = interiorSSBO = 0;
        if (vao) { glDeleteVertexArrays(1, &vao); vao = 0; }
        vertexCount = 0;
        NX = NY = NZ = 0;
    }

private:
    GLuint  vao = 0;
    GLsizei vertexCount = 0;
};
