"""The similarity: each camera's mask in its player's color, weighted by how alike the players move, over the own
player's mask mixed with its foreground."""

# Standard library imports
from dataclasses import dataclass

# Third-party imports
from OpenGL.GL import GL_RGBA16F
from pytweening import easeInOutSine, easeInSine
import numpy as np

# Local application imports
from modules.flow import Port, TextureKind
from modules.gl import Fbo, SwapFbo, Texture, BlendState
from modules.render import LayerBase
from ....settings import SimilarityLayerSettings
from .shaders import LayerComposite, AddMix


@dataclass
class SimilarityInput:
    """What the similarity takes this tick: the own player's `motion` (0 to 1), the players' `similarities` to the
    own player, the number of `active_players`, and the sequencer's `similarity_scale` (0: the own mask only, 1: the
    others' masks at their full similarity)."""
    motion: float
    similarities: np.ndarray
    active_players: int
    similarity_scale: float


class SimilarityLayer(LayerBase):
    """Camera `cam_id`'s similarity, from every camera's `masks` (the color stages' `mask`, each in its player's
    color) and its own `foreground` (its color stage's), at a `SimilarityInput`:

        1. the own mask mixed with the foreground, by how alike all the players move → `own_mix`
        2. the own mix at the own player's motion, the others' masks each at its similarity → `output`
    """

    def __init__(self, cam_id: int, foreground: Texture, masks: dict[int, Texture], settings: SimilarityLayerSettings) -> None:
        self._cam_id: int = cam_id
        self._masks: dict[int, Texture] = masks
        self._foreground: Texture = foreground
        self.settings: SimilarityLayerSettings = settings
        self._input: SimilarityInput | None = None

        self._own_mix_fbo: SwapFbo = SwapFbo()
        self._output_fbo: Fbo = Fbo()

        self._add_mix: AddMix = AddMix()
        self._shader: LayerComposite = LayerComposite()

    def set_input(self, input: SimilarityInput) -> None:
        """What the similarity takes at its next update."""
        self._input = input

    # ========== Output Access ==========

    @property
    def texture(self) -> Texture:
        """The output, RGB premultiplied by its alpha (`LayerComposite` writes each color times its alpha)."""
        return self._output_fbo

    @property
    def ports(self) -> dict[str, Port]:
        """What the monitors show of it, in the order it makes them: `own_mix`, then `output`."""
        ports: dict[str, Port] = {'own_mix': Port(self._own_mix_fbo, TextureKind.IMAGE),
                                  'output': Port(self._output_fbo, TextureKind.IMAGE)}
        return {name: port for name, port in ports.items() if port.texture.allocated}

    # ========== Lifecycle Methods ==========

    def allocate(self, width: int, height: int, internal_format: int | None = None) -> None:
        fmt = internal_format if internal_format is not None else GL_RGBA16F
        self._output_fbo.allocate(width, height, fmt)
        self._own_mix_fbo.allocate(width, height, fmt)
        self._add_mix.allocate()
        self._shader.allocate()

    def deallocate(self) -> None:
        self._output_fbo.deallocate()
        self._own_mix_fbo.deallocate()
        self._add_mix.deallocate()
        self._shader.deallocate()

    def reset(self) -> None:
        self._output_fbo.clear()

    # ========== Processing ==========

    def update(self) -> None:
        """The own mix and the output from the players' similarity and the own player's motion."""
        input: SimilarityInput | None = self._input
        if input is None:
            return
        active_poses: int = input.active_players
        similarities: np.ndarray = input.similarities
        motion: float = easeInOutSine(input.motion)

        # The similarity over its threshold, to its exponent, at the sequencer's similarity scale
        threshold = self.settings.similarity_threshold
        exponent = self.settings.similarity_exponent
        similarities = np.clip((similarities - threshold) / (1.0 - threshold), 0.0, 1.0)
        similarities = np.power(similarities, exponent)
        motion_similarities = similarities * input.similarity_scale

        # The foreground's share: 0 for a single player, else the lowest similarity of the others
        lowest_similarity: float = 0.0
        if active_poses >= 2:
            sorted_similarities = np.sort(motion_similarities)  # Ascending
            lowest_similarity = float(sorted_similarities[-(active_poses - 1)])

        foreground_threshold = self.settings.foreground_threshold
        foreground_blend: float = (lowest_similarity - foreground_threshold) / (1.0 - foreground_threshold)
        foreground_blend = max(0.0, min(1.0, foreground_blend))
        foreground_blend = easeInSine(foreground_blend)

        other_cam_ids: list[int] = [cam_id for cam_id in sorted(self._masks.keys()) if cam_id != self._cam_id]

        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)

        # 1. The own mask mixed with the foreground
        self._own_mix_fbo.swap()
        self._own_mix_fbo.begin()
        self._add_mix.use(self._masks[self._cam_id], self._foreground, foreground_blend)
        self._own_mix_fbo.end()

        # 2. The own mix over the others' masks, each at its weight
        textures: list[Texture] = [self._own_mix_fbo]
        weights: list[float] = [motion]
        for cam_id in other_cam_ids:
            textures.append(self._masks[cam_id])
            weights.append(float(motion_similarities[cam_id]))

        self._output_fbo.begin()
        self._shader.use(textures, weights, self.settings.layered)
        self._output_fbo.end()

        BlendState.pop()

    # ========== Rendering ==========

    def draw(self) -> None:
        """Draw with the configured blend mode's premultiplied form: the picture is its color times its alpha."""
        BlendState.push()
        BlendState.set_blend_mode(self.settings.blend_mode.premultiplied)
        self._output_fbo.draw()
        BlendState.pop()
