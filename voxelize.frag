#version 430 core
// Voxelization - fragment shader
// Marks the voxel under each fragment as solid with an atomic OR.

layout(binding = 0, r32ui) uniform uimage3D voxelGrid;

uniform ivec3 gridDim;               // lattice size NX, NY, NZ

in vec3 gWorldPos;

void main()
{
    // continuous grid position -> integer voxel indices
    ivec3 coords = ivec3(floor(gWorldPos));

    // bounds check against the lattice
    if (coords.x >= 0 && coords.x < gridDim.x &&
        coords.y >= 0 && coords.y < gridDim.y &&
        coords.z >= 0 && coords.z < gridDim.z)
    {
        imageAtomicOr(voxelGrid, coords, 1u);
    }
}
