// ---------------------------------------------------------------------------
// Voxelizer.h
// Turns a triangle mesh (your Model) into the lattice solid mask (1u = body)
// that lbm_init.comp expects in its is_solid[] buffer.
//
//  * gatherTriangles()   : reads positions back from each mesh's VBO (via its
//                          VAO) and the indices from mesh.vert_indices.
//                          Assumes: position = attribute 0, float, >= 3 comps.
//  * voxelizeTriangles() : pure CPU - sizes the domain around the car, marks
//                          every voxel touched by a triangle (exact
//                          triangle/box test), then flood-fills the outside so
//                          the body becomes solid.
//  * voxelizeModel()     : the two above in one call.
//
// Lattice node (i,j,k) sits at world position  origin + (i,j,k) * dx
// Flow direction is +x (inlet at x = 0, outlet at x = NX-1).
// ---------------------------------------------------------------------------
#pragma once

#include <glad/glad.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

struct VoxelizeParams {
    int    carCells       = 20;         // lattice cells along the car's longest dimension
    float  upstream       = 1.0f;       // domain margins, in multiples of the car's longest dimension
    float  downstream     = 1.0f;
    float  side           = 0.8f;       // each side (z)
    float  above          = 0.8f;       // above the roof (y)
    int    groundGapCells = 1;          // cells between the lowest car point and the floor wall
    size_t maxNodes       = 6000000;    // dx is increased automatically if the grid would be larger
    bool   fillInterior   = true;       // false = hollow shell only
    int    closeRadius    = 1;          // seal surface gaps up to ~2*closeRadius voxels before filling (0 = off)
    int    positionAttrib = 0;          // vertex attribute location that holds the position
};

struct VoxelResult {
    int       NX = 0, NY = 0, NZ = 0;
    glm::vec3 origin{0.0f};             // world position of node (0,0,0)
    float     dx = 1.0f;                // lattice spacing in world units
    std::vector<uint32_t> mask;         // NX*NY*NZ, 1u = body

    bool valid() const { return !mask.empty(); }
    glm::mat4 gridToWorld() const {
        return glm::translate(glm::mat4(1.0f), origin) * glm::scale(glm::mat4(1.0f), glm::vec3(dx));
    }
};

// ---------------------------------------------------------------------------
// Domain sizing (shared by CPU and GPU voxelizers)
// ---------------------------------------------------------------------------
struct DomainSpec {
    int N[3] = { 0, 0, 0 };
    glm::vec3 origin{ 0.0f };
    float dx = 1.0f;
    size_t nNodes = 0;
};

inline DomainSpec makeDomain(const glm::vec3& bmin, const glm::vec3& bmax, const VoxelizeParams& p)
{
    DomainSpec d;
    const glm::vec3 ext = bmax - bmin;
    const float L = std::max({ ext.x, ext.y, ext.z });
    if (!(L > 0.0f)) return d;

    float dx = L / (float)std::max(4, p.carCells);
    glm::vec3 dmin, dmax;
    size_t nNodes = 0;

    for (;;) {
        dmin = glm::vec3(bmin.x - p.upstream * L, bmin.y - p.groundGapCells * dx, bmin.z - p.side * L);
        dmax = glm::vec3(bmax.x + p.downstream * L, bmax.y + p.above * L, bmax.z + p.side * L);
        for (int k = 0; k < 3; ++k) d.N[k] = (int)std::ceil((dmax[k] - dmin[k]) / dx) + 1;
        nNodes = (size_t)d.N[0] * d.N[1] * d.N[2];
        if (nNodes <= p.maxNodes) break;
        dx *= (float)std::cbrt((double)nNodes / (double)p.maxNodes) * 1.02f;
    }

    d.origin = dmin;
    d.dx = dx;
    d.nNodes = nNodes;
    return d;
}

// ------------------------------ flood-fill interior -------------------------
// Dilate / erode a 0-1 volume with a 3x3x3 cube (done as three 1D passes).
// edgeValue = what is assumed outside the domain (0 for dilation is irrelevant, 1 = neutral for erosion).
inline void voxelBoxMorph(std::vector<uint8_t>& a, int NX, int NY, int NZ, bool dilate)
{
    const size_t n = a.size();
    for (int axis = 0; axis < 3; ++axis) {
        const std::vector<uint8_t> src = a;
        const size_t stride = axis == 0 ? 1 : axis == 1 ? (size_t)NX : (size_t)NX * NY;
        const int    len    = axis == 0 ? NX : axis == 1 ? NY : NZ;
        for (size_t i = 0; i < n; ++i) {
            const int c = axis == 0 ? (int)(i % NX)
                        : axis == 1 ? (int)((i / NX) % NY)
                                    : (int)(i / ((size_t)NX * NY));
            const uint8_t lo = (c > 0)       ? src[i - stride] : (dilate ? 0 : 1);
            const uint8_t hi = (c < len - 1) ? src[i + stride] : (dilate ? 0 : 1);
            a[i] = dilate ? (uint8_t)(src[i] | lo | hi) : (uint8_t)(src[i] & lo & hi);
        }
    }
}

// Fills the inside of the body.
//  1. the surface is dilated by closeRadius voxels so thin leaks / diagonal gaps become a tight barrier
//  2. the outside is flooded from the domain boundary (6-way)
//  3. everything not reached is solid (interior + the thickened shell)
//  4. that solid set is eroded by closeRadius again, so the outer surface returns to where it was
//     (a morphological closing of the body); the original surface voxels are always kept.
// Gaps wider than ~2*closeRadius voxels (big openings) still let the flood in - raise closeRadius or resolution.
inline void fillVoxelInterior(std::vector<uint32_t>& mask, int NX, int NY, int NZ, int closeRadius = 1)
{
    const size_t nNodes = mask.size();
    auto idx = [&](int x, int y, int z) { return ((size_t)z * NY + y) * NX + x; };

    std::vector<uint8_t> barrier(nNodes);
    for (size_t i = 0; i < nNodes; ++i) barrier[i] = mask[i] ? 1 : 0;
    for (int r = 0; r < closeRadius; ++r) voxelBoxMorph(barrier, NX, NY, NZ, true);

    std::vector<uint8_t>  outside(nNodes, 0);
    std::vector<uint32_t> stack;
    auto push = [&](int x, int y, int z) {
        const size_t i = idx(x, y, z);
        if (!barrier[i] && !outside[i]) { outside[i] = 1; stack.push_back((uint32_t)i); }
    };

    for (int z = 0; z < NZ; ++z)
        for (int y = 0; y < NY; ++y)
            for (int x = 0; x < NX; ++x)
                if (x == 0 || x == NX - 1 || y == 0 || y == NY - 1 || z == 0 || z == NZ - 1)
                    push(x, y, z);

    while (!stack.empty()) {
        const uint32_t i = stack.back(); stack.pop_back();
        const int x = (int)(i % NX);
        const int y = (int)((i / NX) % NY);
        const int z = (int)(i / ((size_t)NX * NY));
        if (x > 0)      push(x - 1, y, z);
        if (x < NX - 1) push(x + 1, y, z);
        if (y > 0)      push(x, y - 1, z);
        if (y < NY - 1) push(x, y + 1, z);
        if (z > 0)      push(x, y, z - 1);
        if (z < NZ - 1) push(x, y, z + 1);
    }

    std::vector<uint8_t> solid(nNodes);
    for (size_t i = 0; i < nNodes; ++i) solid[i] = outside[i] ? 0 : 1;
    for (int r = 0; r < closeRadius; ++r) voxelBoxMorph(solid, NX, NY, NZ, false);

    for (size_t i = 0; i < nNodes; ++i) mask[i] = (solid[i] || mask[i]) ? 1u : 0u;
}

// Closes one-cell slots: a fluid voxel with solid voxels (or a domain wall) on BOTH sides along x, y or z is turned solid.
// Voxelised meshes (grilles, mirrors, panel gaps, wheel arches) leave such slots; a single fluid cell between two bounce-back
// walls has no resolved flow, only huge gradients, and is a classic source of negative populations at high Re.
// x = 0 and x = NX-1 are the inlet / outlet planes and are never filled; the y / z boundary planes count as solid.
// Returns the number of voxels added. Repeat 'passes' times to close 2-3 cell slots as well.
inline size_t closeThinFluidGaps(std::vector<uint32_t>& mask, int NX, int NY, int NZ, int passes = 1)
{
    auto idx = [&](int x, int y, int z) { return ((size_t)z * NY + y) * NX + x; };
    auto solidAt = [&](int x, int y, int z) {
        if (y <= 0 || y >= NY - 1 || z <= 0 || z >= NZ - 1) return true;   // domain walls
        if (x < 0 || x >= NX) return false;
        return mask[idx(x, y, z)] != 0u;
    };
    size_t total = 0;
    for (int p = 0; p < passes; ++p) {
        std::vector<size_t> add;
        for (int z = 1; z < NZ - 1; ++z)
            for (int y = 1; y < NY - 1; ++y)
                for (int x = 1; x < NX - 1; ++x) {
                    if (mask[idx(x, y, z)]) continue;
                    if ((solidAt(x - 1, y, z) && solidAt(x + 1, y, z)) ||
                        (solidAt(x, y - 1, z) && solidAt(x, y + 1, z)) ||
                        (solidAt(x, y, z - 1) && solidAt(x, y, z + 1)))
                        add.push_back(idx(x, y, z));
                }
        for (size_t i : add) mask[i] = 1u;
        total += add.size();
        if (add.empty()) break;
    }
    return total;
}

// Fills fluid voxels that have a body voxel somewhere along ALL six axis directions (+-x, +-y, +-z): the inside of a car
// (cabin, engine bay, hollow sills) that the flood fill could not seal because the mesh has holes or is not watertight.
// Such an inside is connected to the outside only through a few cells; the flow that leaks in is not resolved and the forces on
// the inner walls (including the pressure on openings) contaminate Cd. Only the body mask is used (domain walls do not count), so
// the gap under the car, wheel arches and through-holes that are open along an axis are NOT filled. A hole in the shell leaves only the
// columns lined up with it open (blind, nearly stagnant pockets); everything else inside is filled. Returns the voxel count added.
inline size_t fillShadowedCavities(std::vector<uint32_t>& mask, int NX, int NY, int NZ)
{
    std::vector<uint8_t> seen(mask.size(), 0);      // bit k set: a body voxel lies in direction k from here (+x,-x,+y,-y,+z,-z)
    auto idx = [&](int x, int y, int z) { return ((size_t)z * NY + y) * NX + x; };
    for (int z = 0; z < NZ; ++z)
        for (int y = 0; y < NY; ++y) {
            bool s = false;
            for (int x = 0; x < NX; ++x) { const size_t i = idx(x, y, z); if (s) seen[i] |= 2;  if (mask[i]) s = true; }
            s = false;
            for (int x = NX - 1; x >= 0; --x) { const size_t i = idx(x, y, z); if (s) seen[i] |= 1;  if (mask[i]) s = true; }
        }
    for (int z = 0; z < NZ; ++z)
        for (int x = 0; x < NX; ++x) {
            bool s = false;
            for (int y = 0; y < NY; ++y) { const size_t i = idx(x, y, z); if (s) seen[i] |= 8;  if (mask[i]) s = true; }
            s = false;
            for (int y = NY - 1; y >= 0; --y) { const size_t i = idx(x, y, z); if (s) seen[i] |= 4;  if (mask[i]) s = true; }
        }
    for (int y = 0; y < NY; ++y)
        for (int x = 0; x < NX; ++x) {
            bool s = false;
            for (int z = 0; z < NZ; ++z) { const size_t i = idx(x, y, z); if (s) seen[i] |= 32; if (mask[i]) s = true; }
            s = false;
            for (int z = NZ - 1; z >= 0; --z) { const size_t i = idx(x, y, z); if (s) seen[i] |= 16; if (mask[i]) s = true; }
        }
    size_t added = 0;
    for (size_t i = 0; i < mask.size(); ++i)
        if (!mask[i] && seen[i] == 63) { mask[i] = 1u; ++added; }
    return added;
}

// ------------------------------ triangle / box overlap (SAT) ----------------
inline bool triBoxOverlap(const glm::vec3& c, const glm::vec3& h,
                          const glm::vec3& A, const glm::vec3& B, const glm::vec3& C)
{
    const glm::vec3 v0 = A - c, v1 = B - c, v2 = C - c;
    const glm::vec3 e[3] = { v1 - v0, v2 - v1, v0 - v2 };
    const glm::vec3 axes[3] = { {1, 0, 0}, {0, 1, 0}, {0, 0, 1} };

    auto separated = [&](const glm::vec3& ax) {
        const float p0 = glm::dot(v0, ax), p1 = glm::dot(v1, ax), p2 = glm::dot(v2, ax);
        const float mn = std::min({p0, p1, p2}), mx = std::max({p0, p1, p2});
        const float r  = h.x * std::fabs(ax.x) + h.y * std::fabs(ax.y) + h.z * std::fabs(ax.z);
        return mn > r || mx < -r;
    };

    for (int i = 0; i < 3; ++i)                       // 9 edge x axis tests
        for (int j = 0; j < 3; ++j) {
            const glm::vec3 ax = glm::cross(axes[j], e[i]);
            if (glm::dot(ax, ax) > 1e-20f && separated(ax)) return false;
        }
    for (int j = 0; j < 3; ++j)                       // 3 box face normals
        if (separated(axes[j])) return false;

    const glm::vec3 n = glm::cross(e[0], e[1]);       // triangle plane
    if (glm::dot(n, n) > 1e-20f && separated(n)) return false;
    return true;
}

// ------------------------------ CPU voxelizer --------------------------------
// tris : world-space triangles, 3 consecutive vertices per triangle
inline VoxelResult voxelizeTriangles(const std::vector<glm::vec3>& tris, const VoxelizeParams& p = VoxelizeParams{})
{
    VoxelResult r;
    if (tris.size() < 3) return r;

    glm::vec3 bmin(FLT_MAX), bmax(-FLT_MAX);
    for (const auto& q : tris) { bmin = glm::min(bmin, q); bmax = glm::max(bmax, q); }
    const glm::vec3 ext = bmax - bmin;
    const float L = std::max({ext.x, ext.y, ext.z});
    if (!(L > 0.0f)) return r;

    // ---- domain size ----
    const DomainSpec d = makeDomain(bmin, bmax, p);
    if (!d.nNodes) return r;
    
    r.NX = d.N[0]; r.NY = d.N[1]; r.NZ = d.N[2];
    r.origin = d.origin; r.dx = d.dx;
    r.mask.assign(d.nNodes, 0u);

    const int* N = d.N;
    const glm::vec3& dmin = d.origin;
    const float dx = d.dx;

    auto idx = [&](int x, int y, int z) { return ((size_t)z * N[1] + y) * N[0] + x; };

    // ---- surface voxelization ----
    const glm::vec3 half(dx * 0.5f);
    for (size_t t = 0; t + 2 < tris.size(); t += 3) {
        const glm::vec3 &a = tris[t], &b = tris[t + 1], &c = tris[t + 2];
        const glm::vec3 tmin = glm::min(a, glm::min(b, c));
        const glm::vec3 tmax = glm::max(a, glm::max(b, c));
        int lo[3], hi[3];
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::max(0,        (int)std::floor((tmin[k] - dmin[k]) / dx - 0.5f));
            hi[k] = std::min(N[k] - 1, (int)std::ceil ((tmax[k] - dmin[k]) / dx + 0.5f));
        }
        for (int z = lo[2]; z <= hi[2]; ++z)
        for (int y = lo[1]; y <= hi[1]; ++y)
        for (int x = lo[0]; x <= hi[0]; ++x) {
            const size_t i = idx(x, y, z);
            if (r.mask[i]) continue;
            const glm::vec3 centre = dmin + glm::vec3((float)x, (float)y, (float)z) * dx;
            if (triBoxOverlap(centre, half, a, b, c)) r.mask[i] = 1u;
        }
    }

    // ---- fill the inside ----
    if (p.fillInterior) fillVoxelInterior(r.mask, N[0], N[1], N[2], p.closeRadius);
    return r;
}

// ------------------------------ read bounding box from the GPU -------------
// ModelT must expose  mesh_list[i].VAO  and  mesh_list[i].vert_indices
template <class ModelT>
bool modelBounds(const ModelT& model, const glm::mat4& M, int posAttrib, glm::vec3& bmin, glm::vec3& bmax)
{
    bmin = glm::vec3(FLT_MAX);
    bmax = glm::vec3(-FLT_MAX);
    bool foundAny = false;

    for (size_t m = 0; m < model.mesh_list.size(); ++m) {
        const auto& mesh = model.mesh_list[m];

        GLint vbo = 0, stride = 0, size = 0, type = 0;
        GLvoid* ptr = nullptr;
        glBindVertexArray(mesh.VAO);
        glGetVertexAttribiv(posAttrib, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING, &vbo);
        glGetVertexAttribiv(posAttrib, GL_VERTEX_ATTRIB_ARRAY_STRIDE, &stride);
        glGetVertexAttribiv(posAttrib, GL_VERTEX_ATTRIB_ARRAY_SIZE, &size);
        glGetVertexAttribiv(posAttrib, GL_VERTEX_ATTRIB_ARRAY_TYPE, &type);
        glGetVertexAttribPointerv(posAttrib, GL_VERTEX_ATTRIB_ARRAY_POINTER, &ptr);
        glBindVertexArray(0);

        if (!vbo || type != (GLint)GL_FLOAT || size < 3) {
            std::cerr << "[Voxelizer] mesh " << m << ": attribute " << posAttrib
                << " is not a float vec3 position - skipped bounds check\n";
            continue;
        }
        if (stride == 0) stride = size * (GLint)sizeof(float);
        const size_t offset = (size_t)ptr;

        GLint bytes = 0;
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &bytes);
        std::vector<unsigned char> raw((size_t)bytes);
        glGetBufferSubData(GL_ARRAY_BUFFER, 0, bytes, raw.data());
        glBindBuffer(GL_ARRAY_BUFFER, 0);

        const size_t need = offset + 3 * sizeof(float);
        const size_t nVerts = ((size_t)bytes < need) ? 0 : ((size_t)bytes - need) / (size_t)stride + 1;

        // Iterate through the indices to check only the vertices that actually form the mesh
        const auto& ind = mesh.vert_indices;
        for (size_t idx : ind) {
            if (idx >= nVerts) continue;

            float f[3];
            std::memcpy(f, raw.data() + offset + idx * (size_t)stride, sizeof(f));
            glm::vec3 p = glm::vec3(M * glm::vec4(f[0], f[1], f[2], 1.0f));

            bmin = glm::min(bmin, p);
            bmax = glm::max(bmax, p);
            foundAny = true;
        }
    }
    return foundAny;
}

// ------------------------------ read triangles back from the GPU -------------
// ModelT must expose  mesh_list[i].VAO  and  mesh_list[i].vert_indices
template <class ModelT>
std::vector<glm::vec3> gatherTriangles(const ModelT& model, const glm::mat4& M, int posAttrib = 0)
{
    std::vector<glm::vec3> tris;

    for (size_t m = 0; m < model.mesh_list.size(); ++m) {
        const auto& mesh = model.mesh_list[m];

        GLint vbo = 0, stride = 0, size = 0, type = 0;
        GLvoid* ptr = nullptr;
        glBindVertexArray(mesh.VAO);
        glGetVertexAttribiv(posAttrib, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING, &vbo);
        glGetVertexAttribiv(posAttrib, GL_VERTEX_ATTRIB_ARRAY_STRIDE, &stride);
        glGetVertexAttribiv(posAttrib, GL_VERTEX_ATTRIB_ARRAY_SIZE, &size);
        glGetVertexAttribiv(posAttrib, GL_VERTEX_ATTRIB_ARRAY_TYPE, &type);
        glGetVertexAttribPointerv(posAttrib, GL_VERTEX_ATTRIB_ARRAY_POINTER, &ptr);
        glBindVertexArray(0);

        if (!vbo || type != (GLint)GL_FLOAT || size < 3) {
            std::cerr << "[Voxelizer] mesh " << m << ": attribute " << posAttrib
                      << " is not a float vec3 position - skipped\n";
            continue;
        }
        if (stride == 0) stride = size * (GLint)sizeof(float);
        const size_t offset = (size_t)ptr;

        GLint bytes = 0;
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &bytes);
        std::vector<unsigned char> raw((size_t)bytes);
        glGetBufferSubData(GL_ARRAY_BUFFER, 0, bytes, raw.data());
        glBindBuffer(GL_ARRAY_BUFFER, 0);

        const size_t need   = offset + 3 * sizeof(float);
        const size_t nVerts = ((size_t)bytes < need) ? 0 : ((size_t)bytes - need) / (size_t)stride + 1;

        auto P = [&](size_t i) {
            float f[3];
            std::memcpy(f, raw.data() + offset + i * (size_t)stride, sizeof(f));
            return glm::vec3(M * glm::vec4(f[0], f[1], f[2], 1.0f));
        };

        const auto& ind = mesh.vert_indices;
        for (size_t i = 0; i + 2 < ind.size(); i += 3) {
            const size_t i0 = ind[i], i1 = ind[i + 1], i2 = ind[i + 2];
            if (i0 >= nVerts || i1 >= nVerts || i2 >= nVerts) continue;
            tris.push_back(P(i0)); tris.push_back(P(i1)); tris.push_back(P(i2));
        }
    }
    return tris;
}

template <class ModelT>
VoxelResult voxelizeModel(const ModelT& model, const glm::mat4& M, const VoxelizeParams& p = VoxelizeParams{})
{
    std::vector<glm::vec3> tris = gatherTriangles(model, M, p.positionAttrib);
    std::cout << "[Voxelizer] " << tris.size() / 3 << " triangles read from the model\n";
    return voxelizeTriangles(tris, p);
}
