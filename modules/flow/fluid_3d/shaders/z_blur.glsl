// The z blur: each pixel goes into the box as its point at its z position, blurred along z by a gaussian, its
// sigma uZBlurSigma in true L at the body, fullest at the z position (`z_blur_center`), `#include "z_blur.glsl"`.
// The box maps the depth range near to far onto its depth, so a true L is `z_scale` L of the box there, by the
// pixel's own depth. A boundary value takes the profile at peak 1, a source divides it by its area
// (`z_blur_area`), total 1. A cell takes the share of the body that lies in it, the profile's area between its two
// faces over its length, not the profile at its middle: a body thinner than a cell fills the part of the cell it
// covers, moves smoothly between cells, and comes to the same amount at any number of them; a sigma of 0 puts
// nothing in.
//
// Needs, declared before: uniform sampler2D uZPosition (a z position: red the z position times its weight, green
// the weight) and uniform bool uHasZPosition.

uniform float uZBlurSigma;  // the sigma, true L
uniform vec4  uDepthRange;  // the view's span (m one L spans per m of depth), near and far (m), the box's depth (L); a span of 0 takes a true L as the box's

const float Z_POSITION_FLOOR = 1e-6;    // a weight below it is no z position
const float NO_Z_POSITION = -1.0;       // z_blur_center where there is none: nothing goes in there

// The z blur's center at `uv`: the z position there (red over green, 0 the first layer's middle, 1 the last's),
// NO_Z_POSITION where it has none or without a z position bound
float z_blur_center(vec2 uv) {
    if (!uHasZPosition) return NO_Z_POSITION;
    vec2 z_position = texture(uZPosition, uv).rg;
    return z_position.g > Z_POSITION_FLOOR ? clamp(z_position.r / z_position.g, 0.0, 1.0) : NO_Z_POSITION;
}

// The box's L per true L at `center`: depth_ratio × view_span × d / (far − near), d = near + center × (far − near)
// the depth there; 1 without a view span
float z_scale(float center) {
    float span = uDepthRange.x;
    float near = uDepthRange.y;
    float range = uDepthRange.z - near;
    if (span <= 0.0 || range <= 0.0) return 1.0;
    return uDepthRange.w * span * (near + center * range) / range;
}

// The sigma at `center`, a share of the box's depth
float z_blur_sigma(float center) {
    return uZBlurSigma * z_scale(center) / max(uDepthRange.w, 1e-6);
}

// erf, Abramowitz and Stegun 7.1.26 (its error under 1.5e-7)
float erf_of(float x) {
    float t = 1.0 / (1.0 + 0.3275911 * abs(x));
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x * x);
    return sign(x) * y;
}

// The profile's middle in the depth's own share (0 the front face), for `center` placed as the layers place it
float z_blur_middle(float center, int layers) {
    return (0.5 + center * (float(layers) - 1.0)) / float(layers);
}

// The body's share of the depth from `front` to `back` (shares of the depth, 0 the front), over that length:
// the profile's mean there, 1 at the middle of a thick body
float z_blur_between(float front, float back, float center, int layers) {
    float sigma = z_blur_sigma(center);
    if (sigma <= 1e-6) return 0.0;
    float middle = z_blur_middle(center, layers);
    float scale = 1.0 / (sigma * 1.41421356);
    float area = 0.5 * sigma * 2.50662827 * (erf_of((back - middle) * scale) - erf_of((front - middle) * scale));
    return area / max(back - front, 1e-9);
}

// A cell's share, layer `z` of `layers`
float z_blur_cell(int z, float center, int layers) {
    return z_blur_between(float(z) / float(layers), float(z + 1) / float(layers), center, layers);
}

// The share over one layer's length centered at `z` (cells): for a face, between the cells it joins
float z_blur_at(float z, float center, int layers) {
    return z_blur_between((z - 0.5) / float(layers), (z + 0.5) / float(layers), center, layers);
}

// The cells a body at `center` reaches with a share worth adding, [first, last]: its profile out to 4 sigmas
ivec2 z_blur_cells(float center, int layers) {
    float middle = z_blur_middle(center, layers) * float(layers);
    float reach = 4.0 * z_blur_sigma(center) * float(layers) + 1.0;
    return ivec2(clamp(int(floor(middle - reach)), 0, layers - 1), clamp(int(ceil(middle + reach)), 0, layers - 1));
}

// The shares summed over the grid's layers: what one unit a step puts into a column (the particles' mass)
float z_blur_column(float center, int layers) {
    float sigma = z_blur_sigma(center);
    if (sigma <= 1e-6) return 0.0;
    float middle = z_blur_middle(center, layers);
    float scale = 1.0 / (sigma * 1.41421356);
    float area = 0.5 * sigma * 2.50662827 * (erf_of((1.0 - middle) * scale) - erf_of(-middle * scale));
    return area * float(layers);
}

// The profile's area at `center` in the depth's share, σ √2π: a source's cells divided by it hold a total of 1,
// so its amount per second does not grow with the blur
float z_blur_area(float center) {
    return z_blur_sigma(center) * 2.50662827;
}
