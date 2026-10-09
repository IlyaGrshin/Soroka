#include <metal_stdlib>
#include <SwiftUI/SwiftUI_Metal.h>
using namespace metal;

// Experimental onboarding background: long, soft, motion-blurred streaks drifting along a diagonal, blue palette,
// fine grain (in the spirit of a long-exposure photo).

static float hash21(float2 p) {
    p = fract(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

static float noise(float2 p) {
    float2 i = floor(p), f = fract(p);
    float2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0); // quintic: no creases at cell edges
    return mix(mix(hash21(i), hash21(i + float2(1, 0)), u.x),
               mix(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), u.x), u.y);
}

static float fbm(float2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 3; i++) { // only broad octaves: fine ones stretch into hairlines
        v += a * noise(p);
        p = p * 2.03 + float2(17.0, 9.0);
        a *= 0.5;
    }
    return v;
}

[[ stitchable ]] half4 sorokaStreaks(float2 position, half4 color, float2 size, float time, float dark) {
    float2 uv = position / size.y;
    float t = time * 0.03;

    // Night-leaning sky: deep blue at the top right, a little lighter toward the bottom left.
    float h = clamp(uv.y * 0.8 + (1.0 - position.x / size.x) * 0.35, 0.0, 1.0);
    float3 skyTop = float3(0.05, 0.11, 0.30);
    float3 skyLow = float3(0.20, 0.33, 0.62);
    float3 c = mix(skyTop, skyLow, h);

    // Light cloudiness: soft, slightly stretched patches along a rising diagonal, barely bent, drifting right.
    float angle = 0.38;
    float2 q = float2(cos(angle) * uv.x - sin(angle) * uv.y, sin(angle) * uv.x + cos(angle) * uv.y);
    float warp = fbm(float2(q.x * 0.9 - t, q.y * 1.4 + t * 0.6));
    float2 s = float2(q.x * 0.95 - t * 2.0, q.y * 2.3 + warp * 0.35);
    float wisps = fbm(s) * 0.75 + fbm(s * float2(1.4, 1.6) + float2(t, 5.3)) * 0.25;
    float cloud = smoothstep(0.33, 0.68, wisps); // sparse: light cloudiness, mostly clear sky
    // A second, softer and slower layer for depth.
    float2 s2 = float2(q.x * 0.35 - t * 1.1, q.y * 2.0 - warp * 0.8 + 9.0);
    float haze = smoothstep(0.40, 0.85, fbm(s2));

    // Moonlit clouds: bluish white, never full white.
    c = mix(c, float3(0.42, 0.52, 0.78), haze * 0.12);
    c = mix(c, float3(0.70, 0.78, 0.95), cloud * 0.55);
    if (dark < 0.5) c = mix(c, c * 1.12, 0.5); // a touch lighter in light mode

    // Static fine grain: hides 8-bit banding in the soft gradients (a moving grain flickers like TV static).
    float g = hash21(floor(position)) - 0.5;
    c += g * 0.015;
    return half4(half3(c), 1.0h);
}
