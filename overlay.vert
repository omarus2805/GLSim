#version 330 core

layout (location = 0) in vec3 aPos;

uniform mat4 camMatrix;
uniform mat4 model;
uniform float pointSize; // used when rendering points

void main()
{
    vec4 worldPos = model * vec4(aPos, 1.0);
    gl_Position = camMatrix * worldPos;
    // allow programmable point size (needs GL_PROGRAM_POINT_SIZE enabled)
    gl_PointSize = pointSize;
}