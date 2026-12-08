"""The z blur an injection takes (z_blur.glsl), bound as its uniforms."""
from __future__ import annotations

from OpenGL.GL import glUniform1f, glUniform4f

from modules.gl import ComputeShader
from ..z_blur import ZBlur


def bind_z_blur(shader: ComputeShader, z_blur: ZBlur) -> None:
    """`z_blur` as `uZBlurSigma` and `uDepthRange`."""
    glUniform1f(shader.get_uniform_loc("uZBlurSigma"), z_blur.sigma)
    glUniform4f(shader.get_uniform_loc("uDepthRange"), *z_blur.uniform)
