#version 460 core

// The pressure wave's carried pressures after a step (pressure_wave.py): from the solve's M = dt Π, Π = M / dt and
// P = a Π − carry × Π_last; the new P, P_last, Π, Π_last are P, the old P, Π, the old Π.

in vec2 texCoord;
out vec4 fragColor;

layout(binding = 0) uniform sampler2D uSolved;    // M = dt Π, the solve's pressure (R32F)
layout(binding = 1) uniform sampler2D uCarried;   // P, P_last, Π, Π_last as the solve took them (RGBA32F)
uniform float uTimeStep;   // dt (s)
uniform float uLead;       // a (WaveStep.lead)
uniform float uCarry;      // c / ω (WaveStep.carry)

void main() {
    vec4 last = texture(uCarried, texCoord);
    float pi = texture(uSolved, texCoord).x / uTimeStep;
    fragColor = vec4(uLead * pi - uCarry * last.z, last.x, pi, last.z);
}
