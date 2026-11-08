#version 430 core
struct Particle { vec4 pos; vec4 vel; vec4 force; vec4 rho_p; };
layout(std430, binding = 0) buffer ParticleBuffer { Particle particles[]; };
uniform mat4 camMatrix;
out float velMag;
void main() {
    vec3 p = particles[gl_VertexID].pos.xyz;
    velMag = length(particles[gl_VertexID].vel.xyz);
    gl_Position = camMatrix * vec4(p, 1.0);
    gl_PointSize = 3.0;
}
