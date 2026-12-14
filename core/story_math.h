#pragma once
#include <cmath>
#include <cstring>
#include <cstdint>

// Shared binary32 range reduction. Tiny discrepancies between the S3 and
// desktop libm can change which side of a Q8 rounding threshold a value hits.
namespace bt {
// Only evaluated on shifted logits (x <= 0). Reduce to +/- log(2)/2.
inline float story_exp(float x) {
    if (x < -87.f) return 0.f;
    const int k = int(x * 1.44269504089f - .5f);
    const float r = (x - k * .693359375f) + k * .00021219444005469f;
    float p = 1.f / 5040 + r * (1.f / 40320);
    p = 1.f / 720 + r * p;
    p = 1.f / 120 + r * p;
    p = 1.f / 24 + r * p;
    p = 1.f / 6 + r * p;
    p = .5f + r * p;
    p = 1.f + r * p;
    p = 1.f + r * p;
    const uint32_t bits = uint32_t(k + 127) << 23;
    float power;
#ifdef ESP_PLATFORM
    __builtin_memcpy(&power, &bits, sizeof(power));
#else
    std::memcpy(&power, &bits, sizeof(power));
#endif
    return power * p;
}

inline void story_angle(float x, float &c, float &s) {
    const int k = int(x * .63661977237f + .5f);
    const float r = (x - k * 1.5703125f) - k * .000483826794896619f;
    const float z = r * r;
    const float a = r * (1.f + z * (-1.f / 6 + z * (1.f / 120 + z * (-1.f / 5040 + z / 362880))));
    const float b =
        1.f + z * (-.5f + z * (1.f / 24 + z * (-1.f / 720 + z * (1.f / 40320 - z / 3628800))));
    switch (k & 3) {
    case 0:
        c = b;
        s = a;
        break;
    case 1:
        c = -a;
        s = b;
        break;
    case 2:
        c = -b;
        s = -a;
        break;
    default:
        c = a;
        s = -b;
    }
}
} // namespace bt
