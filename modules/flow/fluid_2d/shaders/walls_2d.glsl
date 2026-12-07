// The 2D fluid's walls, as the 3D's (walls.glsl): one rule for every pass that reads beyond the field's edge. A wall
// is closed or open (`WallMode`, uClosed):
//   closed  solid: nothing passes through; the water slides along freely (free-slip), or slowed over `slip_time`
//           (Navier slip: uWallKeep, the share of the velocity along the wall kept a step)
//   open    the water leaves: the pressure 0 on the wall's face, the velocity carried out unchanged; with the
//           pressure wave the absorbing wall, so its front leaves too
// A value beyond the wall is a ghost cell's, mirrored from the cell inside: the projection, the curl and the
// viscosity read the same wall, so none of them sees one the others do not.
uniform bool uClosed;
uniform float uWallKeep = 1.0;  // the share of the velocity along a closed wall kept a step; 1 free-slip

uniform float uWaveStep = 0.0;  // c dt / a (L), the pressure wave's (WaveStep.wall_step); 0 no wave

// The pressure beyond the wall, the cell inside holding `p`, `h` the cell's side along the wall's normal (L): closed,
// the same (Neumann); open, its negative, so the pressure is 0 on the wall's face (Dirichlet), on every level of the
// multigrid alike. Open with the wave, the absorbing wall's linear part (Engquist and Majda 1977, first order:
// ∂P/∂t + c ∂P/∂n = 0 on the face, stepped by BDF2 as the water is, pressure_wave.py): −(1 − 2b) / (1 + 2b) p,
// b = c dt / (a h), so a front leaves; b 0 is the plain open wall. Its known part is wall_pressure_known's.
float wall_pressure(float p, float h) {
    if (uClosed) return p;
    float b = uWaveStep / h;
    return -(1.0 - 2.0 * b) / (1.0 + 2.0 * b) * p;
}

// The absorbing wall's known part beyond the wall, from the face's old pressures `carried` (wall_carried): 2 carried /
// (1 + 2b); 0 at a closed wall. Only the finest level's right-hand side and the gradient add it.
float wall_pressure_known(float carried, float h) {
    if (uClosed) return 0.0;
    return 2.0 * carried / (1.0 + 2.0 * uWaveStep / h);
}

// The face's old pressures beyond the wall, (b Π − c Π_last) dt / a at `weights` (WaveStep.wall_weights) of the carried
// pressures `carried`: extrapolated from the cell inside, `cell`, and the next one in, `cell + inward`, to the face half
// a cell beyond, as the absorbing wall holds them there
float wall_carried(sampler2D carried, vec4 weights, ivec2 cell, ivec2 inward) {
    return 1.5 * dot(weights, texelFetch(carried, cell, 0)) - 0.5 * dot(weights, texelFetch(carried, cell + inward, 0));
}

// The velocity beyond the wall across `axis` (0 x, 1 y), the cell inside moving `v`: closed, its component through
// the wall turned, so the wall's face carries nothing, and along the wall (2 keep - 1) of it, so the face moves with
// the share the wall keeps; open, the same (zero gradient), so it leaves as it came
vec2 wall_velocity(vec2 v, int axis) {
    if (!uClosed) return v;
    float normal = -v[axis];
    v *= 2.0 * uWallKeep - 1.0;
    v[axis] = normal;
    return v;
}

// The velocity of a cell against a closed wall, braked along it by uWallKeep (the slip); `cell` of `size`
vec2 slip(vec2 v, ivec2 cell, ivec2 size) {
    if (!uClosed || uWallKeep >= 1.0) return v;
    if (cell.x == 0 || cell.x == size.x - 1) v.y *= uWallKeep;
    if (cell.y == 0 || cell.y == size.y - 1) v.x *= uWallKeep;
    return v;
}
