#version 460 core

uniform vec4 color;
uniform vec2 lineWidth;  // Line width in normalized coords (x, y)
uniform vec2 dash;       // Length of a dash and of a gap in normalized coords (x, y); 0 = no dashes

in vec2 texCoord;
out vec4 fragColor;

void main() {
    // Distance from edge (0 at edge, 0.5 at center)
    vec2 dist = abs(texCoord - 0.5);
    vec2 edge = vec2(0.5) - lineWidth;

    // Draw outline only - discard if inside the border
    if (dist.x < edge.x && dist.y < edge.y) {
        discard;
    }

    // Along a vertical line y, along a horizontal one x: every other dash is a gap
    if (dash.x > 0.0 && dash.y > 0.0) {
        float along = dist.x >= edge.x ? texCoord.y / dash.y : texCoord.x / dash.x;
        if (mod(along, 2.0) >= 1.0) {
            discard;
        }
    }

    fragColor = color;
}
