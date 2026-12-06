#version 460 core

// Subtract pressure gradient from velocity to make divergence-free
// v_new = v_old - ∇p

in vec2 texCoord;
out vec2 fragColor;

layout(binding = 0) uniform sampler2D uVelocity;   // Current velocity (RG32F)
layout(binding = 1) uniform sampler2D uPressure;   // Pressure field (R32F)
layout(binding = 2) uniform sampler2D uObstacle;  // Obstacle mask (R8, CLAMP_TO_BORDER=1)
uniform bool uHasObstacles;    // Skip obstacle checks when false

uniform vec2 uHalfRdxInv;  // 0.5 / the cell, L, on x and y
layout(binding = 3) uniform sampler2D uCarried;   // the pressure wave's carried pressure q_old (R32F); read with uWave
uniform bool uWave;            // the pressure wave on: the open wall's known part added beyond it

#include "walls_2d.glsl"

void main() {
    vec2 st = texCoord;

    // Obstacle neighbor values (0 when no obstacles — BCs and clamping inert)
    float oT = 0.0, oB = 0.0, oR = 0.0, oL = 0.0;

    if (uHasObstacles) {
        float obstacle = texture(uObstacle, st).x;
        if (obstacle > 0.5) {
            fragColor = vec2(0.0);
            return;
        }

        oT = textureOffset(uObstacle, st, ivec2(0, 1)).r;
        oB = textureOffset(uObstacle, st, ivec2(0, -1)).r;
        oR = textureOffset(uObstacle, st, ivec2(1, 0)).r;
        oL = textureOffset(uObstacle, st, ivec2(-1, 0)).r;
    }

    // Sample pressure at neighbors
    float pT = textureOffset(uPressure, st, ivec2(0, 1)).x;
    float pB = textureOffset(uPressure, st, ivec2(0, -1)).x;
    float pR = textureOffset(uPressure, st, ivec2(1, 0)).x;
    float pL = textureOffset(uPressure, st, ivec2(-1, 0)).x;
    // Beyond the field the wall's ghost (walls_2d.glsl), each axis by its cell; with the wave its known part too
    vec2 side = 0.5 / uHalfRdxInv;
    float pHere = texture(uPressure, st).x;
    float carried = uWave ? texture(uCarried, st).x : 0.0;
    float pWx = wall_pressure(pHere, side.x) + (uWave ? wall_pressure_known(carried, side.x) : 0.0);
    float pWy = wall_pressure(pHere, side.y) + (uWave ? wall_pressure_known(carried, side.y) : 0.0);
    ivec2 cell = ivec2(gl_FragCoord.xy);
    ivec2 size = textureSize(uPressure, 0);
    if (cell.y + 1 >= size.y) pT = pWy;
    if (cell.y - 1 < 0)       pB = pWy;
    if (cell.x + 1 >= size.x) pR = pWx;
    if (cell.x - 1 < 0)       pL = pWx;

    if (uHasObstacles) {
        float pC = texture(uPressure, st).x;

        // Neumann boundary conditions: zero gradient at obstacles
        pT = mix(pT, pC, oT);
        pB = mix(pB, pC, oB);
        pR = mix(pR, pC, oR);
        pL = mix(pL, pC, oL);
    }

    // Compute and subtract gradient, each axis over its own cell side
    vec2 grad = vec2(uHalfRdxInv.x * (pR - pL), uHalfRdxInv.y * (pT - pB));
    vec2 vOld = texture(uVelocity, st).xy;
    vec2 vNew = vOld - grad;

    // No-penetration: zero velocity component pointing into obstacle neighbors
    if (oR > 0.5) vNew.x = min(vNew.x, 0.0);
    if (oL > 0.5) vNew.x = max(vNew.x, 0.0);
    if (oT > 0.5) vNew.y = min(vNew.y, 0.0);
    if (oB > 0.5) vNew.y = max(vNew.y, 0.0);

    fragColor = vNew;
}
