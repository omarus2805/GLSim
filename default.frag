#version 330 core
out vec4 FragColor;

in vec3 crntPos;
in vec3 Normal;
in vec2 texCoord;

uniform sampler2D diffuse; // Renamed from tex0 to match main.cpp

void main()
{
   FragColor = texture(diffuse, texCoord);
}