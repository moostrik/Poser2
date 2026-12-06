#version 460 core

// The pressure wave's carried pressure after a step, q_new = 2m − q_old: the solve finds the Crank–Nicolson mean
// m = (q_old + q_new) / 2, in the code's pressure q = dt × P (Fluid2D).

in vec2 texCoord;
out float fragColor;

layout(binding = 0) uniform sampler2D uMean;      // m, the solve's pressure (R32F)
layout(binding = 1) uniform sampler2D uCarried;   // q_old as the solve took it, advected and rescaled (R32F)

void main() {
    fragColor = 2.0 * texture(uMean, texCoord).x - texture(uCarried, texCoord).x;
}
