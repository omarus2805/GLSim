#version 430 core
// Voxelization - vertex shader
// Transforms model-space vertices into grid space ([0,gridDim] per axis).
// (With gridDim = 256 this is exactly the 256^3 pseudocode.)

layout(location = 0) in vec3 inPosition;

uniform mat4 modelToGridTransform;   // grid_from_world * model
uniform ivec3 gridDim;               // lattice size NX, NY, NZ

out vec3 vWorldPos;                  // position in grid space

void main()
{
    // local vertex position -> grid space coordinates [0, gridDim]
    vec4 gridPos = modelToGridTransform * vec4(inPosition, 1.0);

    vWorldPos = gridPos.xyz;

    // grid space -> NDC [-1, 1]
    vec3 ndcPos = (gridPos.xyz / vec3(gridDim)) * 2.0 - 1.0;

    gl_Position = vec4(ndcPos, 1.0);
}
