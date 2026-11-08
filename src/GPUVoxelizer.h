// ---------------------------------------------------------------------------
// GPUVoxelizer.h
// Geometry-shader voxelization (voxelize.vert / voxelize.geom / voxelize.frag).
//
//   VoxelResult vox = voxelizeModelGPU(model, modelMatrix, params);
//   lbmGrid.Build(vox, 0.05f);          // same VoxelResult as the CPU voxelizer
//
// How it works
//   1. The model's bounds give the lattice domain (same sizing as the CPU path).
//   2. A zero-filled r32ui 3D image (NX x NY x NZ) is bound to image unit 0.
//   3. Every mesh is drawn with its own VAO (position must be attribute 0) into
//      an attachment-less framebuffer of viewRes x viewRes pixels
//      (viewRes = max(NX,NY,NZ), so 1 pixel = 1 voxel).
//      - vertex shader : model -> grid space
//      - geometry shader: projects each triangle along its dominant axis
//      - fragment shader: imageAtomicOr(voxelGrid, voxel, 1u)
//   4. The image is read back (x-fastest, same layout as is_solid[]) and, if
//      params.fillInterior is set, the inside of the body is flood-filled.
//
// Requires OpenGL 4.3 (image load/store, geometry shaders, empty framebuffers).
// ---------------------------------------------------------------------------
#pragma once

#include <glad/glad.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "Voxelizer.h"

struct GPUVoxelizeParams : VoxelizeParams {
    std::string vertPath = "shaders/voxelize.vert";
    std::string geomPath = "shaders/voxelize.geom";
    std::string fragPath = "shaders/voxelize.frag";
    // Uses GL_NV_conservative_raster when the driver offers it (fewer holes).
    bool useConservativeRaster = true;
};

namespace gpuvox_detail {

inline GLuint buildProgram(const std::vector<std::pair<GLenum, std::string>>& stages)
{
    GLuint prog = glCreateProgram();
    std::vector<GLuint> shaders;
    for (const auto& st : stages) {
        std::ifstream f(st.second);
        if (!f) {
            std::cerr << "[GPUVoxelizer] cannot open " << st.second << '\n';
            for (GLuint s : shaders) glDeleteShader(s);
            glDeleteProgram(prog);
            return 0;
        }
        std::stringstream ss; ss << f.rdbuf();
        const std::string src = ss.str();
        const char* csrc = src.c_str();

        GLuint s = glCreateShader(st.first);
        glShaderSource(s, 1, &csrc, nullptr);
        glCompileShader(s);
        GLint ok = 0; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[4096]; glGetShaderInfoLog(s, sizeof(log), nullptr, log);
            std::cerr << "[GPUVoxelizer] " << st.second << " compile error:\n" << log << '\n';
            glDeleteShader(s);
            for (GLuint t : shaders) glDeleteShader(t);
            glDeleteProgram(prog);
            return 0;
        }
        glAttachShader(prog, s);
        shaders.push_back(s);
    }
    glLinkProgram(prog);
    GLint ok = 0; glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    for (GLuint s : shaders) glDeleteShader(s);
    if (!ok) {
        char log[4096]; glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
        std::cerr << "[GPUVoxelizer] link error:\n" << log << '\n';
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

inline bool hasExtension(const char* name)
{
    GLint n = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &n);
    for (GLint i = 0; i < n; ++i) {
        const char* e = (const char*)glGetStringi(GL_EXTENSIONS, (GLuint)i);
        if (e && std::strcmp(e, name) == 0) return true;
    }
    return false;
}

constexpr GLenum GL_CONSERVATIVE_RASTERIZATION_NV_ = 0x9346;

} // namespace gpuvox_detail

// ModelT must expose mesh_list[i].VAO and mesh_list[i].vert_indices
// Returns an empty VoxelResult (valid() == false) on any error.
template <class ModelT>
VoxelResult voxelizeModelGPU(const ModelT& model, const glm::mat4& M,
                             const GPUVoxelizeParams& p = GPUVoxelizeParams{})
{
    using namespace gpuvox_detail;
    VoxelResult result;

    // ---- 1. domain from the model's bounds ----
    glm::vec3 bmin, bmax;
    if (!modelBounds(model, M, p.positionAttrib, bmin, bmax)) {
        std::cerr << "[GPUVoxelizer] no usable geometry in the model\n";
        return result;
    }
    const DomainSpec d = makeDomain(bmin, bmax, p);
    if (!d.nNodes) { std::cerr << "[GPUVoxelizer] degenerate model bounds\n"; return result; }
    const int NX = d.N[0], NY = d.N[1], NZ = d.N[2];
    const int viewRes = std::max({NX, NY, NZ});

    GLint maxFb = 0, maxVp[2] = {0, 0};
    glGetIntegerv(GL_MAX_FRAMEBUFFER_WIDTH, &maxFb);
    glGetIntegerv(GL_MAX_VIEWPORT_DIMS, maxVp);
    if (viewRes > maxFb || viewRes > maxVp[0] || viewRes > maxVp[1]) {
        std::cerr << "[GPUVoxelizer] grid dimension " << viewRes << " exceeds the driver's framebuffer/viewport limit\n";
        return result;
    }

    GLuint prog = buildProgram({{GL_VERTEX_SHADER,   p.vertPath},
                                {GL_GEOMETRY_SHADER, p.geomPath},
                                {GL_FRAGMENT_SHADER, p.fragPath}});
    if (!prog) return result;

    // ---- remember the state we are about to change ----
    GLint oldFbo = 0, oldVp[4];
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &oldFbo);
    glGetIntegerv(GL_VIEWPORT, oldVp);
    const GLboolean wasDepth = glIsEnabled(GL_DEPTH_TEST);
    const GLboolean wasBlend = glIsEnabled(GL_BLEND);
    const GLboolean wasCull  = glIsEnabled(GL_CULL_FACE);

    // ---- 2. zero-filled r32ui 3D image ----
    GLuint tex = 0, fbo = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_3D, tex);
    glTexStorage3D(GL_TEXTURE_3D, 1, GL_R32UI, NX, NY, NZ);
    {
        std::vector<uint32_t> zeros(d.nNodes, 0u);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        glTexSubImage3D(GL_TEXTURE_3D, 0, 0, 0, 0, NX, NY, NZ, GL_RED_INTEGER, GL_UNSIGNED_INT, zeros.data());
    }
    glBindTexture(GL_TEXTURE_3D, 0);
    glBindImageTexture(0, tex, 0, GL_TRUE, 0, GL_READ_WRITE, GL_R32UI);

    // ---- attachment-less framebuffer: viewRes x viewRes ----
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
    glFramebufferParameteri(GL_DRAW_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH,  viewRes);
    glFramebufferParameteri(GL_DRAW_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_HEIGHT, viewRes);
    const bool fboOk = glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;

    if (fboOk) {
        glViewport(0, 0, viewRes, viewRes);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
        glDisable(GL_CULL_FACE);                 // winding changes with the projection axis

        const bool conservative = p.useConservativeRaster && hasExtension("GL_NV_conservative_raster");
        if (conservative) glEnable(GL_CONSERVATIVE_RASTERIZATION_NV_);

        // model -> world -> grid space; +0.5 so that floor(gridPos) = node index
        // (voxel i is the box of size dx centred on node i)
        const glm::mat4 modelToGrid =
            glm::translate(glm::mat4(1.0f), glm::vec3(0.5f)) *
            glm::scale(glm::mat4(1.0f), glm::vec3(1.0f / d.dx)) *
            glm::translate(glm::mat4(1.0f), -d.origin) * M;

        glUseProgram(prog);
        glUniformMatrix4fv(glGetUniformLocation(prog, "modelToGridTransform"), 1, GL_FALSE, glm::value_ptr(modelToGrid));
        glUniform3i(glGetUniformLocation(prog, "gridDim"), NX, NY, NZ);
        glUniform1i(glGetUniformLocation(prog, "viewRes"), viewRes);

        // ---- 3. draw all meshes ----
        size_t triangles = 0;
        for (size_t m = 0; m < model.mesh_list.size(); ++m) {
            const auto& mesh = model.mesh_list[m];
            glBindVertexArray(mesh.VAO);
            glDrawElements(GL_TRIANGLES, (GLsizei)mesh.vert_indices.size(), GL_UNSIGNED_INT, 0);
            triangles += mesh.vert_indices.size() / 3;
        }
        glBindVertexArray(0);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT);

        if (conservative) glDisable(GL_CONSERVATIVE_RASTERIZATION_NV_);

        // ---- 4. read the image back (x-fastest == is_solid[] layout) ----
        result.NX = NX; result.NY = NY; result.NZ = NZ;
        result.origin = d.origin; result.dx = d.dx;
        result.mask.assign(d.nNodes, 0u);
        glBindTexture(GL_TEXTURE_3D, tex);
        glPixelStorei(GL_PACK_ALIGNMENT, 4);
        glGetTexImage(GL_TEXTURE_3D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, result.mask.data());
        glBindTexture(GL_TEXTURE_3D, 0);

        size_t surface = 0;
        for (uint32_t v : result.mask) surface += (v != 0u);
        for (uint32_t& v : result.mask) v = v ? 1u : 0u;
        if (p.fillInterior) fillVoxelInterior(result.mask, NX, NY, NZ, p.closeRadius);
        size_t solid = 0;
        for (uint32_t v : result.mask) solid += (v != 0u);

        std::cout << "[GPUVoxelizer] " << triangles << " triangles -> " << surface
                  << " surface voxels, " << solid << " solid after fill"
                  << (conservative ? " (conservative raster)" : "") << '\n';
    } else {
        std::cerr << "[GPUVoxelizer] attachment-less framebuffer is not complete\n";
    }

    // ---- restore state / free temporaries ----
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)oldFbo);
    glViewport(oldVp[0], oldVp[1], oldVp[2], oldVp[3]);
    if (wasDepth) glEnable(GL_DEPTH_TEST);
    if (wasBlend) glEnable(GL_BLEND);
    if (wasCull)  glEnable(GL_CULL_FACE);
    glUseProgram(0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    return result;
}
