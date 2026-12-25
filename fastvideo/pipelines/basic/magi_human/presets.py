# SPDX-License-Identifier: Apache-2.0
from fastvideo.api.presets import InferencePreset, PresetStageSpec

_MAGI_HUMAN_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, "
    "paintings, images, static, overall gray, worst quality, low quality, JPEG "
    "compression residue, ugly, incomplete, extra fingers, poorly drawn hands, "
    "poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, "
    "still picture, messy background, three legs, many people in the background, "
    "walking backwards, low quality, worst quality, poor quality, noise, background "
    "noise, hiss, hum, buzz, crackle, static, compression artifacts, MP3 artifacts, "
    "digital clipping, distortion, muffled, muddy, unclear, echo, reverb, room echo, "
    "over-reverberated, hollow sound, distant, washed out, harsh, shrill, piercing, "
    "grating, tinny, thin sound, boomy, bass-heavy, flat EQ, over-compressed, "
    "abrupt cut, jarring transition, sudden silence, looping artifact, music, "
    "instrumental, sirens, alarms, crowd noise, unrelated sound effects, chaotic, "
    "disorganized, messy, cheap sound, emotionless, flat delivery, deadpan, lifeless, "
    "apathetic, robotic, mechanical, monotone, flat intonation, undynamic, boring, "
    "reading from a script, AI voice, synthetic, text-to-speech, TTS, insincere, "
    "fake emotion, exaggerated, overly dramatic, melodramatic, cheesy, cringey, "
    "hesitant, unconfident, tired, weak voice, stuttering, stammering, mumbling, "
    "slurred speech, mispronounced, bad articulation, lisp, vocal fry, creaky voice, "
    "mouth clicks, lip smacks, wet mouth sounds, heavy breathing, audible inhales, "
    "plosives, p-pops, coughing, clearing throat, sneezing, speaking too fast, rushed, "
    "speaking too slow, dragged out, unnatural pauses, awkward silence, choppy, "
    "disjointed, multiple speakers, two voices, background talking, out of tune, "
    "off-key, autotune artifacts"
)

_DENOISE_STAGE = PresetStageSpec(
    name="denoise",
    kind="denoising",
    description="Joint video+audio UniPC flow-matching denoise pass.",
    allowed_overrides=frozenset({"num_inference_steps", "guidance_scale"}),
)

_SHARED_DEFAULTS = {
    "seed": 42,
    "height": 256,
    "width": 480,
    "num_frames": 101,
    "fps": 25,
    "negative_prompt": _MAGI_HUMAN_NEGATIVE_PROMPT,
}


def _preset(name: str, workload: str, description: str, guidance: float = 5.0, steps: int = 32) -> InferencePreset:
    return InferencePreset(
        name=name,
        version=1,
        model_family="magi_human",
        description=description,
        workload_type=workload,
        stage_schemas=(_DENOISE_STAGE,),
        defaults={**_SHARED_DEFAULTS, "guidance_scale": guidance, "num_inference_steps": steps},
    )


MAGI_HUMAN_BASE = _preset(
    "magi_human_base", "t2v",
    "daVinci-MagiHuman base text-to-AV at 256x480, 4s @ 25 fps.",
)
MAGI_HUMAN_DISTILL = _preset(
    "magi_human_distill", "t2v",
    "daVinci-MagiHuman DMD-2 distilled text-to-AV at 256x480, 4s @ 25 fps.",
    guidance=1.0, steps=8,
)
MAGI_HUMAN_BASE_TI2V = _preset(
    "magi_human_base_ti2v", "i2v",
    "daVinci-MagiHuman base text+image-to-AV at 256x480, 4s @ 25 fps.",
)
MAGI_HUMAN_DISTILL_TI2V = _preset(
    "magi_human_distill_ti2v", "i2v",
    "daVinci-MagiHuman DMD-2 distilled text+image-to-AV at 256x480, 4s @ 25 fps.",
    guidance=1.0, steps=8,
)
MAGI_HUMAN_SR_540P = _preset(
    "magi_human_sr_540p", "t2v",
    "daVinci-MagiHuman two-stage base + SR-540p text-to-AV.",
)
MAGI_HUMAN_SR_540P_TI2V = _preset(
    "magi_human_sr_540p_ti2v", "i2v",
    "daVinci-MagiHuman two-stage base + SR-540p text+image-to-AV.",
)
MAGI_HUMAN_SR_1080P = _preset(
    "magi_human_sr_1080p", "t2v",
    "daVinci-MagiHuman two-stage base + SR-1080p text-to-AV.",
)
MAGI_HUMAN_SR_1080P_TI2V = _preset(
    "magi_human_sr_1080p_ti2v", "i2v",
    "daVinci-MagiHuman two-stage base + SR-1080p text+image-to-AV.",
)

ALL_PRESETS = (
    MAGI_HUMAN_BASE,
    MAGI_HUMAN_DISTILL,
    MAGI_HUMAN_BASE_TI2V,
    MAGI_HUMAN_DISTILL_TI2V,
    MAGI_HUMAN_SR_540P,
    MAGI_HUMAN_SR_540P_TI2V,
    MAGI_HUMAN_SR_1080P,
    MAGI_HUMAN_SR_1080P_TI2V,
)
