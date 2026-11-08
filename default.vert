#version 330 core

layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTex; // Changed from location 3 to 2 to match Model.h

out vec3 crntPos;
out vec3 Normal;
out vec2 texCoord;

uniform mat4 camMatrix;
uniform mat4 model;

void main()
{
    // Simplified: Multiply model matrix by position
    crntPos = vec3(model * vec4(aPos, 1.0f));
    
    // Pass data to fragment shader
    Normal = aNormal;
    texCoord = aTex; 
    
    gl_Position = camMatrix * vec4(crntPos, 1.0);
}