"""deep_flow's chain: every layer the renderer runs, in the order it runs, with its size, its shape in a viewport and
when it runs."""

from dataclasses import dataclass
from enum import IntEnum, auto


class ChainLayers(IntEnum):
    """Every layer the renderer runs, in the chain's order, each stage with its monitors; the pose last."""
    # the perception: its frame
    perception_image = 0
    perception_depth = auto()
    perception_monitor = auto()
    # the view
    view =          auto()
    view_monitor =  auto()
    # the density's color
    color =         auto()
    color_monitor = auto()
    # the motion
    motion =        auto()
    motion_monitor = auto()
    # the bridge
    bridge =        auto()
    bridge_monitor = auto()
    # the fluid, whose picture is the final picture
    fluid =         auto()
    fluid_monitor = auto()
    # the app's timings
    time_series =   auto()
    # the pose's monitors
    pose_monitor =  auto()


class Size(IntEnum):
    """The size a layer is allocated at."""
    OUTPUT = 0      # the output, OUTPUT_WIDTH × OUTPUT_HEIGHT
    VIEW = 1        # the view's, the motion's `width` × `height`
    LARGE = 2       # twice the output
    PANEL = 3       # a panel of the main window


@dataclass(frozen=True)
class ChainLayer:
    """A layer of the chain: its size, the layer whose texture is its shape in a viewport (None: the output's), whether
    it runs every tick (else only while a viewport shows it), and whether once per frame."""
    layer: ChainLayers
    size: Size = Size.OUTPUT
    shape: ChainLayers | None = None
    tick: bool = False
    per_perception_frame: bool = False


# Each stage with its layers, the outputs it hands on and its display layers
CHAIN: tuple[ChainLayer, ...] = (
    # the perception: the frame's image and depth into GL
    ChainLayer(ChainLayers.perception_image,        shape=ChainLayers.perception_image, tick=True, per_perception_frame=True),
    ChainLayer(ChainLayers.perception_depth,        shape=ChainLayers.perception_image, tick=True, per_perception_frame=True),   # on the image's view, at the depth's own grid
    ChainLayer(ChainLayers.perception_monitor,      shape=ChainLayers.perception_image),
    # the view: the window cut, the depth read, the mask; then the density's color from them
    ChainLayer(ChainLayers.view,                    Size.VIEW, ChainLayers.view, tick=True, per_perception_frame=True),
    ChainLayer(ChainLayers.view_monitor,            shape=ChainLayers.view),
    ChainLayer(ChainLayers.color,                   Size.VIEW, ChainLayers.view, tick=True, per_perception_frame=True),
    ChainLayer(ChainLayers.color_monitor,           shape=ChainLayers.view),
    # the motion, the bridge, the fluid
    ChainLayer(ChainLayers.motion,                  Size.LARGE, tick=True, per_perception_frame=True),
    ChainLayer(ChainLayers.motion_monitor,          Size.LARGE),
    ChainLayer(ChainLayers.bridge,                  Size.LARGE, tick=True, per_perception_frame=True),
    ChainLayer(ChainLayers.bridge_monitor,          Size.LARGE),
    ChainLayer(ChainLayers.fluid,                   Size.LARGE, tick=True),
    ChainLayer(ChainLayers.fluid_monitor,           Size.LARGE),
    # the pose, beside the chain, in the view's window
    ChainLayer(ChainLayers.pose_monitor,            Size.PANEL, ChainLayers.view),
)
LAYERS: dict[ChainLayers, ChainLayer] = {chain_layer.layer: chain_layer for chain_layer in CHAIN}
MONITORS: tuple[ChainLayers, ...] = (ChainLayers.view_monitor, ChainLayers.color_monitor, ChainLayers.motion_monitor, ChainLayers.bridge_monitor, ChainLayers.fluid_monitor)   # the flow's
TICK_LAYERS: list[ChainLayers] = [chain_layer.layer for chain_layer in CHAIN if chain_layer.tick]
PERCEPTION_FRAME_LAYERS: list[ChainLayers] = [chain_layer.layer for chain_layer in CHAIN if chain_layer.per_perception_frame]

def size_of(layer: ChainLayers) -> Size:
    """The size `layer` is allocated at; a layer the chain does not name is output-sized."""
    return LAYERS[layer].size if layer in LAYERS else Size.OUTPUT


def layers_of(size: Size) -> list[ChainLayers]:
    """The chain's layers allocated at `size`, in order."""
    return [chain_layer.layer for chain_layer in CHAIN if chain_layer.size == size]


def shape_of(layer: ChainLayers) -> ChainLayers | None:
    """The layer whose texture is `layer`'s shape in a viewport; None for the output's."""
    return LAYERS[layer].shape if layer in LAYERS else None
