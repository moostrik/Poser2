"""hd_trio's chain: every layer the renderer runs, in the order it runs, with its size, its shape in a viewport and
whether it runs every tick, and the stages its monitors show."""

from dataclasses import dataclass
from enum import IntEnum, auto


class ChainLayers(IntEnum):
    """Every layer the renderer runs, in the chain's order: the perception frame's image, the flow's stages with their
    monitors, the final picture, then the monitors beside the chain."""
    # the perception: its frame's image
    perception_image =  0
    perception_monitor = auto()
    camera_readings =   auto()
    # the view: the camera image and the mask, centered on the player's pose
    view =              auto()
    view_monitor =      auto()
    # the color: the players' colors and what is made from them: the density's color, the mask, the foreground
    color =             auto()
    color_monitor =     auto()
    # the figure: the player's pose on the view, and the intro figure's
    figure =            auto()
    intro_figure =      auto()
    figure_monitor =    auto()
    # the similarity: the players' masks by how alike they move
    similarity =        auto()
    similarity_monitor = auto()
    # the motion
    motion =            auto()
    motion_monitor =    auto()
    # the bridge
    bridge =            auto()
    bridge_monitor =    auto()
    # the fluid
    fluid =             auto()
    fluid_monitor =     auto()
    # the final picture, which the sequencer's states compose
    composite =         auto()
    # the app's timings
    time_series =       auto()
    # the pose's monitors
    pose_monitor =      auto()
    motion_time =       auto()


class ChainStage(IntEnum):
    """The chain's stages, as a monitor names them, in the data's order."""
    VIEW = 0
    COLOR = auto()
    FIGURE = auto()
    SIMILARITY = auto()
    MOTION = auto()
    BRIDGE = auto()
    FLUID = auto()


class Size(IntEnum):
    """The size a layer is allocated at."""
    OUTPUT = 0      # the output, OUTPUT_WIDTH × OUTPUT_HEIGHT
    LARGE = 1       # twice the output
    PANEL = 2       # a panel of the operator's window
    VIEW = 3        # the view's `width` × `height`


@dataclass(frozen=True)
class ChainLayer:
    """A layer of the chain: its size, the layer whose texture is its shape in a viewport (None: the output's), and
    whether it runs every tick (else the render runs it, or a viewport while it shows it)."""
    layer: ChainLayers
    size: Size = Size.OUTPUT
    shape: ChainLayers | None = None
    tick: bool = False


CHAIN: tuple[ChainLayer, ...] = (
    # the perception frame's layers, run by the render per perception frame (`_run_perception_frames`): its image into GL
    ChainLayer(ChainLayers.perception_image,    shape=ChainLayers.perception_image),
    ChainLayer(ChainLayers.perception_monitor,  shape=ChainLayers.perception_image),
    ChainLayer(ChainLayers.camera_readings,     Size.PANEL, ChainLayers.perception_image),
    # the view: its window from the pose at the capture's time
    ChainLayer(ChainLayers.view,                Size.VIEW, ChainLayers.view),
    ChainLayer(ChainLayers.view_monitor,        Size.VIEW, ChainLayers.view),
    # the color, as the view: the similarity takes its mask and its foreground
    ChainLayer(ChainLayers.color,               Size.VIEW, ChainLayers.view),
    ChainLayer(ChainLayers.color_monitor,       Size.VIEW, ChainLayers.view),
    # the figure, every tick, since the final picture composes it whether a viewport shows it or not
    ChainLayer(ChainLayers.figure,              tick=True),
    ChainLayer(ChainLayers.intro_figure),       # ticked by the intro figure, while it plays
    ChainLayer(ChainLayers.figure_monitor),
    # the similarity, run by the render every tick with its input, after every camera's color (`_run_similarities`)
    ChainLayer(ChainLayers.similarity),
    ChainLayer(ChainLayers.similarity_monitor),
    # the flow's stages, the motion and the bridge run per perception frame, the fluid a step a tick
    ChainLayer(ChainLayers.motion,              Size.LARGE),
    ChainLayer(ChainLayers.motion_monitor,      Size.LARGE),
    ChainLayer(ChainLayers.bridge,              Size.LARGE),
    ChainLayer(ChainLayers.bridge_monitor,      Size.LARGE),
    ChainLayer(ChainLayers.fluid,               Size.LARGE),
    ChainLayer(ChainLayers.fluid_monitor,       Size.LARGE),
    # the final picture, composed by the sequencer's states
    ChainLayer(ChainLayers.composite,           Size.LARGE),
    # beside the chain
    ChainLayer(ChainLayers.time_series),
    ChainLayer(ChainLayers.pose_monitor,        Size.PANEL, ChainLayers.view),
    ChainLayer(ChainLayers.motion_time,         Size.PANEL, ChainLayers.perception_image),
)
LAYERS: dict[ChainLayers, ChainLayer] = {chain_layer.layer: chain_layer for chain_layer in CHAIN}
MONITORS: tuple[ChainLayers, ...] = (ChainLayers.view_monitor, ChainLayers.color_monitor, ChainLayers.figure_monitor, ChainLayers.similarity_monitor, ChainLayers.motion_monitor, ChainLayers.bridge_monitor, ChainLayers.fluid_monitor)  # the flow's
CHAIN_MONITORS: frozenset[ChainLayers] = frozenset({ChainLayers.composite})     # the monitors that show a layer of the chain, which runs every tick
TICK_LAYERS: list[ChainLayers] = [chain_layer.layer for chain_layer in CHAIN if chain_layer.tick]


def size_of(layer: ChainLayers) -> Size:
    """The size `layer` is allocated at; a layer the chain does not name is output-sized."""
    return LAYERS[layer].size if layer in LAYERS else Size.OUTPUT


def shape_of(layer: ChainLayers) -> ChainLayers | None:
    """The layer whose texture is `layer`'s shape in a viewport; None for the output's."""
    return LAYERS[layer].shape if layer in LAYERS else None
