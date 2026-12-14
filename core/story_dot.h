#pragma once
#include <stdint.h>

// Signed Q8 matrix-vector product. Matrix is row-major and tightly packed.
// Align all buffers to 16 bytes. cols must be a positive multiple of 16.
// No readable guards are needed. Keep vector and out in internal SRAM on S3.
// For arbitrary int8 inputs, cols <= 131056 guarantees a signed 32-bit result.
#ifdef __cplusplus
extern "C" {
#endif
#if defined(ESP_PLATFORM) && !defined(STORY_DOT_SCALAR)
void story_dot(const int8_t *matrix, const int8_t *vector, int32_t *out, int rows, int cols);
#else
static inline void story_dot(const int8_t *matrix, const int8_t *vector, int32_t *out, int rows,
                             int cols) {
    for (int r = 0; r < rows; ++r, matrix += cols) {
        int32_t sum = 0;
        for (int j = 0; j < cols; ++j) sum += (int32_t)matrix[j] * vector[j];
        out[r] = sum;
    }
}
#endif
#ifdef __cplusplus
}
#endif
