#version 330 core

out vec4 FragColor;

uniform vec3 color; // set to e.g. vec3(0.8,0.8,0.8) for fill, vec3(0,0,0) for wire or vec3(1,0,0) for points

void main()
{
    FragColor = vec4(color, 1.0);
}