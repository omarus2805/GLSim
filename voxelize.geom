#version 430 core
// Voxelization - geometry shader
// Projects every triangle along its dominant normal axis (axis swizzling) so
// the rasterizer covers the largest possible area, which gives the fewest holes.
//
// The viewport is viewRes x viewRes with viewRes = max(NX, NY, NZ), so one pixel
// is exactly one voxel for all three projection planes, even for non-cubic grids.
// (With a 256^3 grid, viewRes = 256 and this is exactly the pseudocode:
//  xy / 128 - 1  ==  xy * (2/256) - 1,  z / 256.)

layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;

uniform int viewRes;

in  vec3 vWorldPos[];
out vec3 gWorldPos;

void main()
{
    // triangle edges in grid space
    vec3 edge1 = vWorldPos[1] - vWorldPos[0];
    vec3 edge2 = vWorldPos[2] - vWorldPos[0];

    // absolute surface normal -> dominant axis
    vec3 normal = abs(cross(edge1, edge2));

    float s = 2.0 / float(viewRes);     // grid units -> NDC scale
    float d = 1.0 / float(viewRes);     // depth scale (depth is not used for anything)

    for (int i = 0; i < 3; ++i) {
        gWorldPos = vWorldPos[i];

        if (normal.z > normal.x && normal.z > normal.y) {
            gl_Position = vec4(vWorldPos[i].xy * s - 1.0, vWorldPos[i].z * d, 1.0);
        } else if (normal.x > normal.y && normal.x > normal.z) {
            gl_Position = vec4(vWorldPos[i].yz * s - 1.0, vWorldPos[i].x * d, 1.0);
        } else {
            gl_Position = vec4(vWorldPos[i].xz * s - 1.0, vWorldPos[i].y * d, 1.0);
        }
        EmitVertex();
    }
    EndPrimitive();
}
