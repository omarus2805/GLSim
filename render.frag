#version 430 core
in float velMag;
out vec4 FragColor;
void main() {
    float normalized_v = clamp(velMag / 200.0, 0.0, 1.0);
    FragColor = vec4(normalized_v, 0.2, 1.0 - normalized_v, 1.0);
}
