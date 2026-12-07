#version 460 core

layout(binding = 0) uniform sampler2D src;
uniform float opacity;
uniform bool premultiplied;     // the color is already times its alpha: the opacity scales all four channels

in vec2 texCoord;
out vec4 fragColor;

void main() {
    vec4 color = texture(src, texCoord);
    fragColor = premultiplied ? color * opacity : vec4(color.rgb, color.a * opacity);
}
