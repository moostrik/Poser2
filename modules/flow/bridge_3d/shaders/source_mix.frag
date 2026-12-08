#version 460 core

// SourceMix
// The bridge's mix: up to seven sources, each times its weight, summed (RGB); a source at weight 0 adds
// nothing. With `lengths`, the length of each source's xyz times its weight, summed, for an amount; a scalar
// source (`scalars`, red alone, the mask) gives its red, read as red: a single-channel texture reads (r, r, r, 1).
// The velocities share one unit, so their weights are shares, not gains; an amount's are its shares over its
// reference speed. With `capped` the sum is held at 1, a presence.

layout(binding = 0) uniform sampler2D tex0;
layout(binding = 1) uniform sampler2D tex1;
layout(binding = 2) uniform sampler2D tex2;
layout(binding = 3) uniform sampler2D tex3;
layout(binding = 4) uniform sampler2D tex4;
layout(binding = 5) uniform sampler2D tex5;
layout(binding = 6) uniform sampler2D tex6;
uniform float weights[7];
uniform bool scalars[7];
uniform bool lengths;
uniform bool capped;

in vec2 texCoord;
out vec4 fragColor;

vec3 term(sampler2D tex, float weight, bool scalar) {
    if (weight == 0.0) return vec3(0.0);     // a source at weight 0 is not read, whatever it holds
    if (scalar) return vec3(texture(tex, texCoord).r * weight);
    vec3 value = texture(tex, texCoord).rgb;
    return lengths ? vec3(length(value)) * weight : value * weight;
}

void main() {
    vec3 sum = term(tex0, weights[0], scalars[0]) + term(tex1, weights[1], scalars[1]) + term(tex2, weights[2], scalars[2])
             + term(tex3, weights[3], scalars[3]) + term(tex4, weights[4], scalars[4]) + term(tex5, weights[5], scalars[5])
             + term(tex6, weights[6], scalars[6]);
    if (capped) sum = min(sum, vec3(1.0));
    fragColor = vec4(sum, 0.0);   // w unused
}
