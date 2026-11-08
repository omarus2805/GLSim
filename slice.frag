#version 430 core

// Colours a slice of the lattice from the macroscopic moments written by lbm_step.comp.
//   mode 0: speed |u|            mode 1: density (pressure) deviation rho - 1
//   mode 2: vorticity magnitude |curl u|
// Solid nodes (car body, floor, walls) are discarded so the car mesh stays visible.

in vec3 gridPos;
out vec4 FragColor;

uniform int   NX;
uniform int   NY;
uniform int   NZ;
uniform int   mode;
uniform float uRef;         // reference (inlet) velocity
uniform float rhoRange;     // +/- density range mapped to the colour bar
uniform float vortRange;    // vorticity magnitude mapped to 1.0
uniform float alpha;        // slice opacity (translucent so tracers behind it stay visible)

layout(std430, binding = 1) readonly buffer FlagBuffer  { uint flags[]; };
layout(std430, binding = 4) readonly buffer MacroBuffer { vec4 macro[]; };

int nodeOf(ivec3 p)
{
    p = clamp(p, ivec3(0), ivec3(NX - 1, NY - 1, NZ - 1));
    return (p.z * NY + p.y) * NX + p.x;
}

vec3 U(ivec3 p) { return macro[nodeOf(p)].yzw; }

// Google "Turbo" colormap (polynomial approximation by A. Mikhailov)
vec3 turbo(float x)
{
    const vec4 kR4 = vec4( 0.13572138,   4.61539260, -42.66032258,  132.13108234);
    const vec4 kG4 = vec4( 0.09140261,   2.19418839,   4.84296658,  -14.18503333);
    const vec4 kB4 = vec4( 0.10667330,  12.64194608, -60.58204836,  110.36276771);
    const vec2 kR2 = vec2(-152.94239396, 59.28637943);
    const vec2 kG2 = vec2(   4.27729857,  2.82956604);
    const vec2 kB2 = vec2( -89.90310912, 27.34824973);

    x = clamp(x, 0.0, 1.0);
    vec4 v4 = vec4(1.0, x, x * x, x * x * x);
    vec2 v2 = v4.zw * v4.z;
    return clamp(vec3(dot(v4, kR4) + dot(v2, kR2),
                      dot(v4, kG4) + dot(v2, kG2),
                      dot(v4, kB4) + dot(v2, kB2)), 0.0, 1.0);
}

void main()
{
    ivec3 p   = clamp(ivec3(floor(gridPos + 0.5)), ivec3(0), ivec3(NX - 1, NY - 1, NZ - 1));
    int   idx = nodeOf(p);

    if (flags[idx] == 3u) discard;

    vec4  m = macro[idx];
    float t = 0.0;

    if (mode == 0) {
        t = length(m.yzw) / (1.5 * uRef);
    }
    else if (mode == 1) {
        t = 0.5 + 0.5 * (m.x - 1.0) / rhoRange;
    }
    else {
        vec3 dUdx = 0.5 * (U(p + ivec3(1, 0, 0)) - U(p - ivec3(1, 0, 0)));
        vec3 dUdy = 0.5 * (U(p + ivec3(0, 1, 0)) - U(p - ivec3(0, 1, 0)));
        vec3 dUdz = 0.5 * (U(p + ivec3(0, 0, 1)) - U(p - ivec3(0, 0, 1)));
        vec3 curl = vec3(dUdy.z - dUdz.y, dUdz.x - dUdx.z, dUdx.y - dUdy.x);
        t = length(curl) / vortRange;
    }

    FragColor = vec4(turbo(t), alpha);
}
