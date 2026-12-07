// The box's walls: one rule for every pass that reads beyond the box's edge, included where it reads (`#include
// "walls.glsl"`). Per axis a wall is closed or open (`WallMode`, uClosed 1 or 0):
//   closed  solid: nothing passes through; the water slides along freely (free-slip, the textbook's,
//           Bridson), or slowed over `slip_time` (Navier slip, the layer along the wall a coarse grid
//           cannot resolve, modelled: uWallKeep, the share of the velocity along the wall kept a step)
//   open    the water leaves: the pressure 0 on the wall's face, the velocity carried out unchanged; with the
//           pressure wave the absorbing wall, so its front leaves too
// A value beyond the wall is a ghost cell's, mirrored from the cell inside: the projection, the curl and the
// confinement read the same wall, so none of them sees one the others do not.
//
// Needs: uniform ivec3 uClosed;  (per axis, 1 closed)

uniform float uWallKeep = 1.0;  // the share of the velocity along a closed wall kept a step; 1 free-slip
uniform vec3 uWallCourant = vec3(0.0);  // per axis c dt / (a h), the pressure wave's at this level's cell (WaveStep); 0 no wave

// Whether `cell` lies beyond the box on `axis`
bool beyond(ivec3 cell, ivec3 size, int axis) {
    return cell[axis] < 0 || cell[axis] >= size[axis];
}

// The pressure beyond the wall on `axis`, the cell inside holding `p`: closed, the same (no gradient across, no
// push through the wall); open, its negative, so the pressure is 0 on the wall's face, at every level of the
// multigrid alike (a ghost of 0 would put that 0 half a cell further out on each level, a different place). Open
// with the wave, the absorbing wall's linear part (Engquist and Majda 1977, first order: ∂P/∂t + c ∂P/∂n = 0 on the
// face, stepped by BDF2 as the water is, pressure_wave.py): −(1 − 2b) / (1 + 2b) p, b = uWallCourant, so a front
// leaves; b 0 is the plain open wall. Its known part is wall_pressure_known's.
float wall_pressure(float p, int axis) {
    if (uClosed[axis] == 1) return p;
    float b = uWallCourant[axis];
    return -(1.0 - 2.0 * b) / (1.0 + 2.0 * b) * p;
}

// The absorbing wall's known part beyond the wall on `axis`, from the face's old pressures `carried` (wall_carried):
// 2 carried / (1 + 2b); 0 at a closed wall. Only the finest level's right-hand side and the gradient add it.
float wall_pressure_known(float carried, int axis) {
    if (uClosed[axis] == 1) return 0.0;
    return 2.0 * carried / (1.0 + 2.0 * uWallCourant[axis]);
}

// The velocity beyond a closed wall on `axis`, or inside an obstacle's cell, the cell beside it moving `v`: its
// component through the wall turned, along it (2 keep - 1) of it (the slip)
vec3 closed_velocity(vec3 v, int axis) {
    float normal = -v[axis];
    v *= 2.0 * uWallKeep - 1.0;
    v[axis] = normal;
    return v;
}

// The velocity beyond the wall on `axis`, the cell inside moving `v`: closed, its component through the wall
// turned, so the face between them carries nothing, and along the wall (2 keep - 1) of it, so the face moves
// with the share the wall keeps: all of it free-slip (no shear), none with the water held; open, the same
// (zero gradient), so it leaves as it came
vec3 wall_velocity(vec3 v, int axis) {
    if (uClosed[axis] == 0) return v;
    return closed_velocity(v, axis);
}

// The face's old pressures, (b Π − c Π_last) dt / a of the carried pressures (WaveStep.wall_weights), half a cell
// beyond the cell inside holding `inside`, the next cell in holding `next`: extrapolated from the two, as the
// absorbing wall holds them on the face
float wall_carried(float inside, float next) {
    return 1.5 * inside - 0.5 * next;
}
