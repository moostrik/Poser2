"""Settings of the generator from face crop to grin: one card per stage of the ComfyUI workflow
(the face detection and crop, SMILE's own, are under the camera settings).

The panel is the source of truth: every run fills these values into the workflow, whose own values
only served as the defaults here.
"""

from enum import Enum

from modules.settings import BaseSettings, Field, Group, Pinned, Widget

from ..paths import DATA


class ConnectionSettings(BaseSettings):
    host:          Field[str]   = Field("127.0.0.1", access=Field.INIT, widget=Widget.ip_field, description="ComfyUI server address")
    port:          Field[int]   = Field(8188, access=Field.INIT, widget=Widget.number_field, description="ComfyUI server port")
    workflow:      Field[str]   = Field(f"{DATA}/comfy/smile_workflow.json", access=Field.INIT, description="Workflow in ComfyUI API format (structure only)")
    connected:     Field[bool]  = Field(False, access=Field.READ, description="Connected to ComfyUI")
    status:        Field[str]   = Field("", access=Field.READ, description="Generator status")
    last_duration: Field[float] = Field(0.0, access=Field.READ, pinned=Pinned.MAIN, description="Duration of the last generation (s)")
    job_timeout:   Field[float] = Field(45.0, min=10.0, max=300.0, step=5.0, description="Give up on a visitor (generation and grin) after this many seconds")



class StyleSettings(BaseSettings):
    """One style: how the visitor is described and how the portrait is painted."""
    max_tokens:  Field[int] = Field(120, min=64, max=512, step=8, description="Maximum length of the description (tokens)")
    repetition_penalty: Field[float] = Field(1.0, min=1.0, max=1.5, step=0.05, description="Penalty on repeated words (1 = none; higher can drop the commas)")
    instruction: Field[str] = Field("Describe this person for a text-to-image prompt. Only visible physical features: gender, age group (one of: child, adolescent, young adult, adult, middle-aged, elderly), race and ethnicity, hair style, face shape, facial features. No clothing, no background, no expression, no mention of color, no negatives. Short comma-separated phrases on one line. Output only the phrases. Example: male, young adult, east asian, short straight hair, oval face, thin lips",
                                    widget=Widget.textarea, newline=True, description="What QwenVL is asked about the face")
    prefix:      Field[str] = Field("", newline=True, description="Text before the description")
    suffix:      Field[str] = Field(" (super model: 1.5), (serious expression: 2.2)", description="Text after the description")
    description: Field[str] = Field("", access=Field.READ, widget=Widget.textarea, newline=True, description="Last prompt of this style: prefix + description + suffix")
    prompt:      Field[str] = Field("BREAK nude portrait by (David LaChapelle: 1.4), bold artificial hues, high contrast, harsh dramatic light, 2000s BREAK",
                                    widget=Widget.textarea, newline=True, description="Style prompt")
    negative:    Field[str] = Field("(text, logo), clothing, (necklace), blurred, illustration, 3d, 2d, painting, cartoons, crooked teeth, ugly teeth",
                                    widget=Widget.textarea, description="Negative prompt")

    # three LoRA slots (the workflow's three LoRA nodes, in their order): a file and one strength for
    # the model and the text encoder
    lora_options:    Field[list[str]] = Field(["none", "clothing_slider.safetensors", "looking_at_viewer.safetensors", "dark.safetensors"],
                                              access=Field.READ, visible=False, description="LoRA files offered by ComfyUI")
    lora_1:          Field[str]   = Field("clothing_slider.safetensors", widget=Widget.text_select, options=lora_options, newline=True, description="LoRA file (none = off)")
    lora_1_strength: Field[float] = Field(1.0, min=-5.0, max=5.0, step=0.05, description="LoRA strength (0 = off)")
    lora_2:          Field[str]   = Field("looking_at_viewer.safetensors", widget=Widget.text_select, options=lora_options, newline=True, description="LoRA file (none = off)")
    lora_2_strength: Field[float] = Field(1.0, min=-5.0, max=5.0, step=0.05, description="LoRA strength (0 = off)")
    lora_3:          Field[str]   = Field("dark.safetensors", widget=Widget.text_select, options=lora_options, newline=True, description="LoRA file (none = off)")
    lora_3_strength: Field[float] = Field(-0.5, min=-5.0, max=5.0, step=0.05, description="LoRA strength (0 = off)")


class PortraitSettings(BaseSettings):
    sampler_options:   Field[list[str]] = Field(["lcm"], access=Field.READ, visible=False, description="Samplers offered by ComfyUI")
    scheduler_options: Field[list[str]] = Field(["exponential"], access=Field.READ, visible=False, description="Schedulers offered by ComfyUI")
    checkpoint_options: Field[list[str]] = Field(["realvisxlV40_v40Bakedvae.safetensors"], access=Field.READ, visible=False, description="Checkpoints offered by ComfyUI")
    lora_options:      Field[list[str]] = Field(["none", "dmd2_sdxl_4step_lora_fp16.safetensors"], access=Field.READ, visible=False, description="LoRA files offered by ComfyUI")

    # the model of both styles: a checkpoint, and a LoRA that distils it (few steps, low CFG) in part or in full
    checkpoint:         Field[str]   = Field("realvisxlV40_v40Bakedvae.safetensors", widget=Widget.text_select, options=checkpoint_options, description="Checkpoint (SDXL)")
    distill_lora:       Field[str]   = Field("dmd2_sdxl_4step_lora_fp16.safetensors", widget=Widget.text_select, options=lora_options, description="Distillation LoRA on the checkpoint, e.g. DMD2 (none = off)")
    distill_strength:   Field[float] = Field(1.0, min=0.0, max=1.5, step=0.05, description="Distillation LoRA strength (0 = off, 1 = fully distilled)")
    steps:             Field[int]   = Field(4, min=1, max=30, step=1, newline=True, description="Sampler steps")
    cfg:                Field[float] = Field(1.2, min=0.5, max=10.0, step=0.1, description="Prompt guidance (CFG)")
    sampler:            Field[str]   = Field("lcm", widget=Widget.text_select, options=sampler_options, description="Sampler")
    scheduler:          Field[str]   = Field("exponential", widget=Widget.text_select, options=scheduler_options, description="Scheduler")
    embedding_strength: Field[float] = Field(1.0, min=0.0, max=2.0, step=0.05, newline=True, description="InstantID face likeness (ip weight)")
    keypoint_strength:  Field[float] = Field(1.0, min=0.0, max=2.0, step=0.05, description="InstantID face pose (keypoints ControlNet)")
    depth_strength:     Field[float] = Field(0.5, min=0.0, max=2.0, step=0.05, newline=True, description="Depth ControlNet strength")
    depth_end:          Field[float] = Field(0.5, min=0.0, max=1.0, step=0.05, description="Depth ControlNet stops at this part of the steps")
    full_preview:       Field[bool]  = Field(True, newline=True, description="Step previews decoded with the real VAE (off: ComfyUI's quick previews)")
    fixed_seed:         Field[bool]  = Field(False, description="Same seeds every run, to compare settings (off: random)")


class GrinCurve(Enum):
    SMOOTHSTEP  = 'smoothstep'
    LINEAR      = 'linear'
    EASE_IN     = 'ease_in'
    EASE_OUT    = 'ease_out'
    SINE_IN_OUT = 'sine_in_out'


class Prefer(Enum):
    EVEN        = 'even'
    MIN         = 'min'
    MIN_STRONG  = 'min_strong'
    MAX         = 'max'
    MAX_STRONG  = 'max_strong'
    ENDS        = 'ends'
    ENDS_STRONG = 'ends_strong'


class GrinSettings(BaseSettings):
    loop:              Field[bool]  = Field(False, description="Replay the grin with the current values, without a new portrait (testing)")
    still:              Field[bool]  = Field(False, description="Show only the peak pose as a still that follows the settings (testing)")
    still_position:     Field[float] = Field(1.0, min=0.0, max=1.0, step=0.01, description="Where the still sits in every range: 0 = min, 1 = max")
    frames:             Field[int]   = Field(150, min=10, max=300, step=10, newline=True, description="Frames of the grin; it lasts frames / Grin fps (Sequence tab)")
    face_region:        Field[float] = Field(2.0, min=1.5, max=3.0, step=0.1, description="Area around the face that LivePortrait animates, relative to the face")
    stitching:          Field[bool]  = Field(True, description="LivePortrait stitching (shifts the head; off keeps it in place)")
    ease:              Field[GrinCurve] = Field(GrinCurve.SINE_IN_OUT, newline=True, description="Curve from neutral to the peak and back")
    midpoint:           Field[float] = Field(0.7, min=0.0, max=1.0, step=0.01, description="Moment of the peak, as part of the animation")
    midpoint_deviation: Field[float] = Field(0.2, min=0.0, max=0.5, step=0.01, description="Each parameter peaks at a random moment within midpoint +- this")

    # every value: one row, the peak is random between min and max (equal = no variation); the still
    # shows min at position 0 and max at 1, as set, so max can be the lower number
    # prefer: where the random value tends to land (a curve over the draw, see workflow.PREFER_CURVES)
    smile_min:   Field[float] = Field(2.0, min=-30.0, max=30.0, step=0.1, newline=True, row_label="Smile", label="Min", description="Smile at the peak: random between min and max")
    smile_max:   Field[float] = Field(2.0, min=-30.0, max=30.0, step=0.1, label="Max", description="Smile at the peak: random between min and max")
    smile_prefer:   Field[Prefer] = Field(Prefer.EVEN, label="Prefer", width=32, description="Where the random value tends to land between min and max")
    aaa_min:     Field[float] = Field(-20.0, min=-30.0, max=30.0, step=0.1, newline=True, row_label="Aaa", label="Min", description="Mouth 'aaa' at the peak: random between min and max")
    aaa_max:     Field[float] = Field(-20.0, min=-30.0, max=30.0, step=0.1, label="Max", description="Mouth 'aaa' at the peak: random between min and max")
    aaa_prefer:     Field[Prefer] = Field(Prefer.EVEN, label="Prefer", width=32, description="Where the random value tends to land between min and max")
    eee_min:     Field[float] = Field(-10.0, min=-30.0, max=30.0, step=0.1, newline=True, row_label="Eee", label="Min", description="Mouth 'eee' at the peak: random between min and max")
    eee_max:     Field[float] = Field(-10.0, min=-30.0, max=30.0, step=0.1, label="Max", description="Mouth 'eee' at the peak: random between min and max")
    eee_prefer:     Field[Prefer] = Field(Prefer.EVEN, label="Prefer", width=32, description="Where the random value tends to land between min and max")
    woo_min:     Field[float] = Field(-20.0, min=-30.0, max=30.0, step=0.1, newline=True, row_label="Woo", label="Min", description="Mouth 'woo' at the peak: random between min and max")
    woo_max:     Field[float] = Field(-20.0, min=-30.0, max=30.0, step=0.1, label="Max", description="Mouth 'woo' at the peak: random between min and max")
    woo_prefer:     Field[Prefer] = Field(Prefer.EVEN, label="Prefer", width=32, description="Where the random value tends to land between min and max")
    eyebrow_min: Field[float] = Field(7.5, min=-30.0, max=30.0, step=0.1, newline=True, row_label="Eyebrow", label="Min", description="Eyebrows at the peak: random between min and max")
    eyebrow_max: Field[float] = Field(7.5, min=-30.0, max=30.0, step=0.1, label="Max", description="Eyebrows at the peak: random between min and max")
    eyebrow_prefer: Field[Prefer] = Field(Prefer.EVEN, label="Prefer", width=32, description="Where the random value tends to land between min and max")
    blink_min:   Field[float] = Field(-9.0, min=-30.0, max=30.0, step=0.1, newline=True, row_label="Blink", label="Min", description="Eyes open (-) / closed (+) at the peak: random between min and max")
    blink_max:   Field[float] = Field(-9.0, min=-30.0, max=30.0, step=0.1, label="Max", description="Eyes open (-) / closed (+) at the peak: random between min and max")
    blink_prefer:   Field[Prefer] = Field(Prefer.EVEN, label="Prefer", width=32, description="Where the random value tends to land between min and max")
    wink_min:    Field[float] = Field(0.0, min=-30.0, max=30.0, step=0.1, newline=True, row_label="Wink", label="Min", description="Wink at the peak: random between min and max")
    wink_max:    Field[float] = Field(0.0, min=-30.0, max=30.0, step=0.1, label="Max", description="Wink at the peak: random between min and max")
    wink_prefer:    Field[Prefer] = Field(Prefer.EVEN, label="Prefer", width=32, description="Where the random value tends to land between min and max")
    pupil_x_min: Field[float] = Field(0.0, min=-15.0, max=15.0, step=0.1, newline=True, row_label="Pupil X", label="Min", description="Gaze left / right at the peak: random between min and max")
    pupil_x_max: Field[float] = Field(0.0, min=-15.0, max=15.0, step=0.1, label="Max", description="Gaze left / right at the peak: random between min and max")
    pupil_x_prefer: Field[Prefer] = Field(Prefer.EVEN, label="Prefer", width=32, description="Where the random value tends to land between min and max")
    pupil_y_min: Field[float] = Field(0.0, min=-15.0, max=15.0, step=0.1, newline=True, row_label="Pupil Y", label="Min", description="Gaze up / down at the peak: random between min and max")
    pupil_y_max: Field[float] = Field(0.0, min=-15.0, max=15.0, step=0.1, label="Max", description="Gaze up / down at the peak: random between min and max")
    pupil_y_prefer: Field[Prefer] = Field(Prefer.EVEN, label="Prefer", width=32, description="Where the random value tends to land between min and max")
    pitch_min:   Field[float] = Field(-15.0, min=-30.0, max=30.0, step=0.5, newline=True, row_label="Pitch", label="Min", description="Head nod (degrees): random between min and max")
    pitch_max:   Field[float] = Field(0.0, min=-30.0, max=30.0, step=0.5, label="Max", description="Head nod (degrees): random between min and max")
    pitch_prefer:   Field[Prefer] = Field(Prefer.EVEN, label="Prefer", width=32, description="Where the random value tends to land between min and max")
    yaw_min:     Field[float] = Field(-15.0, min=-30.0, max=30.0, step=0.5, newline=True, row_label="Yaw", label="Min", description="Head turn (degrees): random between min and max")
    yaw_max:     Field[float] = Field(15.0, min=-30.0, max=30.0, step=0.5, label="Max", description="Head turn (degrees): random between min and max")
    yaw_prefer:     Field[Prefer] = Field(Prefer.EVEN, label="Prefer", width=32, description="Where the random value tends to land between min and max")
    roll_min:    Field[float] = Field(-15.0, min=-30.0, max=30.0, step=0.5, newline=True, row_label="Roll", label="Min", description="Head tilt (degrees): random between min and max")
    roll_max:    Field[float] = Field(15.0, min=-30.0, max=30.0, step=0.5, label="Max", description="Head tilt (degrees): random between min and max")
    roll_prefer:    Field[Prefer] = Field(Prefer.EVEN, label="Prefer", width=32, description="Where the random value tends to land between min and max")


class StyleMode(Enum):
    A    = 'A'
    B    = 'B'
    BOTH = 'Both'


class GeneratorSettings(BaseSettings):
    style_mode:     Field[StyleMode] = Field(StyleMode.BOTH, description="Style of the visitors: only A, only B, or both in turn")
    style_visitors_a: Field[int] = Field(26, min=1, max=100, step=1, label="Visitors A", description="Visitors in style A before B takes over, with Both")
    style_visitors_b: Field[int] = Field(26, min=1, max=100, step=1, label="Visitors B", description="Visitors in style B before A takes over, with Both")
    style_current:  Field[str] = Field("A", access=Field.READ, description="Style of the current visitor: A (music: Smooth) or B (music: Party)")
    skip_generation: Field[bool] = Field(False, newline=True, description="Debug: only describe and depth, no portrait and no grin")
    skip_animation:  Field[bool] = Field(False, description="Debug: no grin animation, the portrait is the result")

    connection: Group[ConnectionSettings] = Group(ConnectionSettings)
    style_a:    Group[StyleSettings]      = Group(StyleSettings)    # style 0000
    style_b:    Group[StyleSettings]      = Group(StyleSettings)    # style 0001
    portrait:   Group[PortraitSettings]   = Group(PortraitSettings)
    grin:       Group[GrinSettings]       = Group(GrinSettings)
