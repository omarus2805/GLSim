#version 430 core

// Draws one axis-aligned slice through the lattice as a quad (6 vertices, no VBO).
// Positions are in grid space (node i at integer i); `model` = gridToWorld.

uniform mat4  camMatrix;
uniform mat4  model;
uniform int   NX;
uniform int   NY;
uniform int   NZ;
uniform int   axis;        // 0 = x-slice, 1 = y-slice, 2 = z-slice
uniform float slicePos;    // node index of the slice along `axis`

out vec3 gridPos;

const vec2 corners[6] = vec2[6](
    vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
    vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
);

void main()
{
    vec2 q = corners[gl_VertexID];
    vec3 p;
    if (axis == 0)      p = vec3(slicePos, q.x * float(NY) - 0.5, q.y * float(NZ) - 0.5);
    else if (axis == 1) p = vec3(q.x * float(NX) - 0.5, slicePos, q.y * float(NZ) - 0.5);
    else                p = vec3(q.x * float(NX) - 0.5, q.y * float(NY) - 0.5, slicePos);

    gridPos     = p;
    gl_Position = camMatrix * model * vec4(p, 1.0);
}
