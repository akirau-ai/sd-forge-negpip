import re
from pathlib import Path


JPEG_EXTENSIONS = {".jpg", ".jpeg"}
_SEED_PATTERN = re.compile(r"(?:^|,\s*)Seed:\s*(-?\d+)(?:\s*,|$)")


def is_jpeg_filename(filename: str) -> bool:
    return Path(filename).suffix.lower() in JPEG_EXTENSIONS


def replace_infotext_prompts(
    infotext: str,
    prompt: str,
    negative_prompt: str,
    expected_seed: int,
) -> str:
    """Replace only the prompt header of a generated-image infotext."""

    _prompt_block, separator, generation_params = infotext.rpartition("\n")
    if not separator:
        return infotext

    seed_match = _SEED_PATTERN.search(generation_params)
    if seed_match is None or int(seed_match.group(1)) != int(expected_seed):
        return infotext

    negative_prompt_text = f"\nNegative prompt: {negative_prompt}" if negative_prompt else ""
    return f"{prompt}{negative_prompt_text}\n{generation_params}".strip()


def correct_jpeg_infotext(params, active_processing, save_prompt_comments: bool = False) -> bool:
    """Correct generated JPEG metadata without mutating generation prompts."""

    if params.p is not active_processing or not is_jpeg_filename(params.filename):
        return False

    p = params.p
    if (
        save_prompt_comments
        and hasattr(p, "_all_prompts_c")
        and hasattr(p, "_all_negative_prompts_c")
    ):
        return False

    batch_index = getattr(p, "batch_index", None)
    iteration = getattr(p, "iteration", None)
    if not isinstance(batch_index, int) or not isinstance(iteration, int):
        return False

    image_index = iteration * p.batch_size + batch_index
    if not (
        0 <= image_index < len(p.all_prompts)
        and image_index < len(p.all_negative_prompts)
        and image_index < len(p.all_seeds)
    ):
        return False

    infotext = params.pnginfo.get("parameters")
    if not isinstance(infotext, str):
        return False

    corrected = replace_infotext_prompts(
        infotext,
        p.all_prompts[image_index],
        p.all_negative_prompts[image_index],
        p.all_seeds[image_index],
    )
    if corrected == infotext:
        return False

    params.pnginfo["parameters"] = corrected
    return True
