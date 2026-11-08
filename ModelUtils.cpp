#include "Model.h"

unsigned int meshSSBO;

void SetupMeshSSBO(const Model& model) {
    std::vector<glm::vec4> allVertices;
    for (const auto& mesh : model.mesh_list) {
        for (const auto& v : mesh.vert_positions) {
            allVertices.push_back(glm::vec4(v, 1.0f));
        }
    }

    glGenBuffers(1, &meshSSBO);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, meshSSBO);
    glBufferData(GL_SHADER_STORAGE_BUFFER,
        allVertices.size() * sizeof(glm::vec4),
        allVertices.data(),
        GL_STATIC_DRAW);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, meshSSBO);
}