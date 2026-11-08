#version 430 core
// One line segment per (node, axis). Vertex id -> segment = id/2, end = id%2,
// node = segment/3, axis = segment%3. Filtered-out segments are moved outside
// the clip volume (zero length, never rasterised).
layout(std430, binding = 1) readonly buffer FlagBuffer { uint flags[]; };

uniform int   NX;
uniform int   NY;
uniform int   NZ;
uniform int   stride;
uniform int   showInterior;
uniform float interiorAlpha;
uniform mat4  camMatrix;   // projection * view  (camera.Matrix)
uniform mat4  model;       // lattice -> world

out vec4 vCol;

int nodeIndex(ivec3 p) { return (p.z * NY + p.y) * NX + p.x; }

// 0 fluid, 1 inlet, 2 outlet, 3 domain wall, 4 car body
int classify(ivec3 p)
{
    uint f = flags[nodeIndex(p)];
    if (f == 1u) return 1;
    if (f == 2u) return 2;
    if (f == 3u) {
        bool boundary = p.x == 0 || p.x == NX - 1 || p.y == 0 || p.y == NY - 1 ||
                        p.z == 0 || p.z == NZ - 1;
        return boundary ? 3 : 4;
    }
    return 0;
}

void main()
{
    int seg  = gl_VertexID >> 1;
    int end  = gl_VertexID & 1;
    int node = seg / 3;
    int axis = seg - node * 3;

    ivec3 a = ivec3(node % NX, (node / NX) % NY, node / (NX * NY));
    ivec3 d = ivec3(0);
    d[axis] = stride;
    ivec3 b = a + d;

    bool valid = (a.x % stride == 0) && (a.y % stride == 0) && (a.z % stride == 0) &&
                 b.x < NX && b.y < NY && b.z < NZ;
    int cls = 0;
    if (valid) {
        int ca = classify(a);
        int cb = classify(b);
        // with stride > 1 a segment spans several cells: skip ones that cross
        // between different node types (they would poke out of the body/walls)
        if (stride > 1 && ca != cb) valid = false;
        cls = max(ca, cb);
        if (cls == 0 && showInterior == 0) valid = false;
    }
    if (!valid) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        vCol = vec4(0.0);
        return;
    }

    vec4 col = vec4(0.75, 0.75, 0.75, interiorAlpha);        // fluid
    if      (cls == 1) col = vec4(0.20, 0.90, 0.30, 1.0);    // inlet  - green
    else if (cls == 2) col = vec4(0.95, 0.25, 0.25, 1.0);    // outlet - red
    else if (cls == 3) col = vec4(0.55, 0.70, 0.95, 0.8);    // wall   - light blue
    else if (cls == 4) col = vec4(1.00, 0.60, 0.10, 1.0);    // body   - orange
    vCol = col;

    ivec3 p = (end == 0) ? a : b;
    gl_Position = camMatrix * model * vec4(vec3(p), 1.0);
}
