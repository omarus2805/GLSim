#version 430 core

layout(location = 0) in vec4 aParticle;   // xyz = grid position, w = speed (w < 0: dead slot)

uniform mat4  camMatrix;
uniform mat4  model;                      // gridToWorld
uniform float pointSize;
uniform float uRef;

out float vSpeed;

void main()
{
    if (aParticle.w < 0.0) {              // dead slot: push outside the clip volume
        gl_Position  = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        vSpeed       = 0.0;
        return;
    }
    gl_Position  = camMatrix * model * vec4(aParticle.xyz, 1.0);
    gl_PointSize = pointSize;
    vSpeed       = aParticle.w / (1.5 * uRef);
}
