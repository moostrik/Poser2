"""hd_trio's chain: every layer the renderer runs, in the order it runs, with its size, its shape in a viewport and
whether it runs every tick."""

from dataclasses import dataclass
from enum import IntEnum, auto


class ChainLayers(IntEnum):
    """Every layer the renderer runs, in the chain's order: the perception frame's parts, the flow's stages with their
    monitors, the show's layers on the view after the color, the show, then the monitors beside the chain."""
    # the perception: its frame's image, and its player's mask, foreground and crop, cut at their box of it
    perception_image =  0
    cam_mask =          auto()
    cam_foreground =    auto()
    cam_crop =          auto()
    perception_monitor = auto()
    camera_readings =   auto()
    # the view: the camera image and the mask, centered on the player's pose
    view =              auto()
    view_monitor =      auto()
    # the density's color
    color =             auto()
    color_monitor =     auto()
    # the show's layers on the view
    foreground =        auto()
    view_pose =         auto()
    intro_pose =        auto()
    silhouette =        auto()
    # the motion
    motion =            auto()
    motion_monitor =    auto()
    # the bridge
    bridge =            auto()
    bridge_monitor =    auto()
    # the fluid
    fluid =             auto()
    fluid_monitor =     auto()
    # the show, which the show's states compose
    composite =         auto()
    # the app's timings
    time_series =       auto()
    # the pose's monitors
    pose_monitor =      auto()
    motion_time =       auto()


class Size(IntEnum):
    """The size a layer is allocated at."""
    OUTPUT = 0      # the output, OUTPUT_WIDTH × OUTPUT_HEIGHT
    LARGE = 1       # twice the output
    PANEL = 2       # a panel of the operator's window
    VIEW = 3        # the view's `width` × `height`


@dataclass(frozen=True)
class ChainLayer:
    """A layer of the chain: its size, the layer whose texture is its shape in a viewport (None: the output's), and
    whether it runs every tick (else only while a viewport shows it)."""
    layer: ChainLayers
    size: Size = Size.OUTPUT
    shape: ChainLayers | None = None
    tick: bool = False


CHAIN: tuple[ChainLayer, ...] = (
    # the perception: the frame's parts into GL
    ChainLayer(ChainLayers.perception_image,    shape=ChainLayers.perception_image, tick=True),
    ChainLayer(ChainLayers.cam_mask,            tick=True),
    ChainLayer(ChainLayers.cam_foreground,      tick=True),
    ChainLayer(ChainLayers.cam_crop,            tick=True),
    ChainLayer(ChainLayers.perception_monitor,  shape=ChainLayers.perception_image),
    ChainLayer(ChainLayers.camera_readings,     Size.PANEL, ChainLayers.perception_image),
    # the view, every tick: its window follows the pose
    ChainLayer(ChainLayers.view,                Size.VIEW, ChainLayers.view, tick=True),
    ChainLayer(ChainLayers.view_monitor,        Size.VIEW, ChainLayers.view),
    # the density's color, run by the render (`_run_flow`)
    ChainLayer(ChainLayers.color),
    ChainLayer(ChainLayers.color_monitor,       Size.VIEW, ChainLayers.view),
    # the show's layers on the view, every tick, the silhouette after every camera's foreground
    ChainLayer(ChainLayers.foreground,          tick=True),
    ChainLayer(ChainLayers.view_pose,           tick=True),
    ChainLayer(ChainLayers.intro_pose),         # ticked by the intro figure, while it plays
    ChainLayer(ChainLayers.silhouette,          tick=True),
    # the flow's stages, run by the render (`_run_flow`)
    ChainLayer(ChainLayers.motion,              Size.LARGE),
    ChainLayer(ChainLayers.motion_monitor,      Size.LARGE),
    ChainLayer(ChainLayers.bridge,              Size.LARGE),
    ChainLayer(ChainLayers.bridge_monitor,      Size.LARGE),
    ChainLayer(ChainLayers.fluid,               Size.LARGE),
    ChainLayer(ChainLayers.fluid_monitor,       Size.LARGE),
    # the show, composed by the show's states
    ChainLayer(ChainLayers.composite,           Size.LARGE),
    # beside the chain
    ChainLayer(ChainLayers.time_series),
    ChainLayer(ChainLayers.pose_monitor,        Size.PANEL, ChainLayers.perception_image),
    ChainLayer(ChainLayers.motion_time,         Size.PANEL, ChainLayers.perception_image),
)
LAYERS: dict[ChainLayers, ChainLayer] = {chain_layer.layer: chain_layer for chain_layer in CHAIN}
MONITORS: tuple[ChainLayers, ...] = (ChainLayers.view_monitor, ChainLayers.color_monitor, ChainLayers.motion_monitor, ChainLayers.bridge_monitor, ChainLayers.fluid_monitor)  # the flow's
CHAIN_MONITORS: frozenset[ChainLayers] = frozenset({ChainLayers.foreground, ChainLayers.view_pose, ChainLayers.silhouette,
                                                    ChainLayers.composite})     # the monitors that show a layer of the chain, which runs every tick
TICK_LAYERS: list[ChainLayers] = [chain_layer.layer for chain_layer in CHAIN if chain_layer.tick]


def size_of(layer: ChainLayers) -> Size:
    """The size `layer` is allocated at; a layer the chain does not name is output-sized."""
    return LAYERS[layer].size if layer in LAYERS else Size.OUTPUT


def shape_of(layer: ChainLayers) -> ChainLayers | None:
    """The layer whose texture is `layer`'s shape in a viewport; None for the output's."""
    return LAYERS[layer].shape if layer in LAYERS else None
