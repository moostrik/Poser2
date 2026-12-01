"""deep_flow's chain: every layer the renderer runs, in the order it runs, with its size, its shape in a viewer and
when it runs."""

from dataclasses import dataclass
from enum import IntEnum, auto

from ..settings import PoseFrame


class ChainLayers(IntEnum):
    """Every layer the renderer runs, in the chain's order, each stage with its monitors; the pose last."""
    # the input: the inference frame
    inference_frame_image = 0
    inference_frame_depth = auto()
    input_monitor = auto()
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
    # the fluid, its picture the show
    fluid =         auto()
    fluid_monitor = auto()
    # the app's timings
    time_series =   auto()
    # the pose: the camera's image and its crop, and the pose's monitors
    cam_image =     auto()
    cam_crop =      auto()
    pose_monitor =  auto()


class Size(IntEnum):
    """The size a layer is allocated at."""
    OUTPUT = 0      # the output, OUTPUT_WIDTH × OUTPUT_HEIGHT
    VIEW = 1        # the view's, the motion's `width` × `height`
    LARGE = 2       # twice the output
    PANEL = 3       # a panel of the main window


@dataclass(frozen=True)
class ChainLayer:
    """A layer of the chain: its size, the layer whose texture is its shape in a viewer (None: the output's), whether
    it runs every tick (else only while a viewer shows it), and whether once per frame."""
    layer: ChainLayers
    size: Size = Size.OUTPUT
    shape: ChainLayers | None = None
    tick: bool = False
    per_inference_frame: bool = False


# Each stage with its layers, the outputs it hands on and its display layers
CHAIN: tuple[ChainLayer, ...] = (
    # the frame: the camera's image and its crop, the frame's image and depth into GL
    ChainLayer(ChainLayers.cam_image,               shape=ChainLayers.cam_image, tick=True),
    ChainLayer(ChainLayers.cam_crop,                shape=ChainLayers.cam_crop, tick=True),
    ChainLayer(ChainLayers.inference_frame_image,   shape=ChainLayers.inference_frame_image, tick=True, per_inference_frame=True),
    ChainLayer(ChainLayers.inference_frame_depth,   shape=ChainLayers.inference_frame_image, tick=True, per_inference_frame=True),   # on the image's view, at the depth's own grid
    ChainLayer(ChainLayers.input_monitor,           shape=ChainLayers.inference_frame_image),
    # the view: the window cut, the depth read, the mask; then the density's color from them
    ChainLayer(ChainLayers.view,                    Size.VIEW, ChainLayers.view, tick=True, per_inference_frame=True),
    ChainLayer(ChainLayers.view_monitor,            shape=ChainLayers.view),
    ChainLayer(ChainLayers.color,                   Size.VIEW, ChainLayers.view, tick=True, per_inference_frame=True),
    ChainLayer(ChainLayers.color_monitor,           shape=ChainLayers.view),
    # the motion, the bridge, the fluid
    ChainLayer(ChainLayers.motion,                  Size.LARGE, tick=True, per_inference_frame=True),
    ChainLayer(ChainLayers.motion_monitor,          Size.LARGE),
    ChainLayer(ChainLayers.bridge,                  Size.LARGE, tick=True, per_inference_frame=True),
    ChainLayer(ChainLayers.bridge_monitor,          Size.LARGE),
    ChainLayer(ChainLayers.fluid,                   Size.LARGE, tick=True),
    ChainLayer(ChainLayers.fluid_monitor,           Size.LARGE),
    # the pose, beside the chain: its shape its frame's (`DeepFlowRender._monitor_size`)
    ChainLayer(ChainLayers.pose_monitor,            Size.PANEL),
)
LAYERS: dict[ChainLayers, ChainLayer] = {chain_layer.layer: chain_layer for chain_layer in CHAIN}
POSE_SHAPES: dict[PoseFrame, ChainLayers] = {PoseFrame.CROP: ChainLayers.cam_crop, PoseFrame.VIEW: ChainLayers.view}
MONITORS: tuple[ChainLayers, ...] = (ChainLayers.view_monitor, ChainLayers.color_monitor, ChainLayers.motion_monitor, ChainLayers.bridge_monitor, ChainLayers.fluid_monitor)   # the flow's
TICK_LAYERS: list[ChainLayers] = [chain_layer.layer for chain_layer in CHAIN if chain_layer.tick]
INFERENCE_FRAME_LAYERS: list[ChainLayers] = [chain_layer.layer for chain_layer in CHAIN if chain_layer.per_inference_frame]

def size_of(layer: ChainLayers) -> Size:
    """The size `layer` is allocated at; a layer the chain does not name is output-sized."""
    return LAYERS[layer].size if layer in LAYERS else Size.OUTPUT


def layers_of(size: Size) -> list[ChainLayers]:
    """The chain's layers allocated at `size`, in order."""
    return [chain_layer.layer for chain_layer in CHAIN if chain_layer.size == size]


def shape_of(layer: ChainLayers) -> ChainLayers | None:
    """The layer whose texture is `layer`'s shape in a viewer; None for the output's."""
    return LAYERS[layer].shape if layer in LAYERS else None
