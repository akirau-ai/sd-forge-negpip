import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.processing import StableDiffusionProcessing

import torch
from lib_negpip import IS_NEO, INCOMPATIBLE_EXTENSIONS
from lib_negpip.anima import patch_anima_negpip
from lib_negpip.infotext import correct_jpeg_infotext
from lib_negpip.sd import patch_sd_negpip
from lib_negpip.utils import NEG_PATTERN, any_negative, hr_dealer, reset_prompt_cache

from modules import scripts, shared
from modules.prompt_parser import (
    SdConditioning,
    get_learned_conditioning,
    get_learned_conditioning_prompt_schedules,
)
from modules.script_callbacks import (
    CFGDenoiserParams,
    ImageSaveParams,
    on_before_image_saved,
    on_cfg_denoiser,
)


def _verify_ext(p: " StableDiffusionProcessing"):
    for ext in p.scripts.scripts:
        if ext.title() not in INCOMPATIBLE_EXTENSIONS:
            continue
        if p.script_args[ext.args_from] is True:
            return False

    return True


class NegPiP(scripts.Script):
    _patched: list[bool] = [False, False]
    _ROUND_WEIGHT_PARSE = re.compile(r"\(\s*([^()\n]+?)\s*:\s*([+-]?\d*\.?\d+)\s*\)")

    def __init__(self):
        self.active: bool = False

        self.is_xl: bool
        self.is_anima: bool
        self.is_hr: bool

        self.tokenizer: torch.nn.Module

        self.has_hr_p: bool
        self.has_hr_n: bool
        self.rev: bool
        self.batch_size: int

        self.conds: list[torch.Tensor]
        self.c_len: int
        self.c_tokens: list[int]
        self.conds_all: list[list[tuple[int, list[tuple[torch.Tensor, int]]]]]
        self.hr_conds_all: list[list[tuple[int, list[tuple[torch.Tensor, int]]]]]

        self.unconds: list[torch.Tensor]
        self.uc_len: int
        self.uc_tokens: list[int]
        self.unconds_all: list[list[tuple[int, list[tuple[torch.Tensor, int]]]]]
        self.hr_unconds_all: list[list[tuple[int, list[tuple[torch.Tensor, int]]]]]

        on_cfg_denoiser(self.denoiser_callback)
        on_before_image_saved(self.before_image_saved)

    def _current_mode_signature(self, p: "StableDiffusionProcessing") -> tuple[str, bool]:
        if IS_NEO and not p.sd_model.is_webui_legacy_model():
            if type(p.sd_model).__name__ == "Anima":
                return ("anima", False)

        return ("sd", p.sd_model.is_sdxl)

    def _debug_context(self, p: "StableDiffusionProcessing") -> str:
        checkpoint = getattr(getattr(p.sd_model, "sd_checkpoint_info", None), "name_for_extra", None)
        hr_checkpoint = getattr(p, "hr_checkpoint_name", None)
        model_name = type(p.sd_model).__name__
        return (
            f"model={model_name}, checkpoint={checkpoint}, "
            f"hr_checkpoint={hr_checkpoint}, is_hr={self.is_hr}"
        )

    def _current_checkpoint_signature(self, p: "StableDiffusionProcessing") -> str | None:
        return getattr(getattr(p.sd_model, "sd_checkpoint_info", None), "filename", None)

    @classmethod
    def _clamp_round_weight_match(cls, match: re.Match[str]) -> str:
        text = match.group(1).strip()
        weight = float(match.group(2))
        clamped = max(-1.3, min(1.3, weight))
        if clamped == weight:
            return match.group(0)
        return f"({text}:{clamped:.1f})"

    @classmethod
    def _clamp_round_prompt_weights(cls, prompts):
        if isinstance(prompts, list):
            updated = [cls._ROUND_WEIGHT_PARSE.sub(cls._clamp_round_weight_match, prompt) for prompt in prompts]
            changed = sum(1 for before, after in zip(prompts, updated) if before != after)
            return updated, changed

        if isinstance(prompts, str):
            updated = cls._ROUND_WEIGHT_PARSE.sub(cls._clamp_round_weight_match, prompts)
            return updated, int(updated != prompts)

        return prompts, 0

    def _clear_runtime_state(self):
        self.active = False

        self.is_xl = False
        self.is_anima = False
        self.is_hr = False
        self.active_checkpoint_signature = None
        self.active_processing = None

        self.tokenizer = None

        self.conds = None
        self.c_tokens = None
        self.conds_all = None
        self.hr_conds_all = None

        self.unconds = None
        self.uc_tokens = None
        self.unconds_all = None
        self.hr_unconds_all = None

    def _unpatch_all(self):
        patch_sd_negpip(None, NegPiP, unpatch=True)
        patch_anima_negpip(NegPiP, unpatch=True)

    def _enable_anima(self, p: "StableDiffusionProcessing"):
        self.is_anima = True
        patch_anima_negpip(NegPiP)
        reset_prompt_cache(p)
        p.extra_generation_params["NegPiP"] = True
        self.active = True

    def _enable_sd(self, p: "StableDiffusionProcessing"):
        self.is_xl = p.sd_model.is_sdxl
        self.batch_size = p.batch_size
        self.has_hr_p, self.has_hr_n = hr_dealer(p)
        self.rev = p.sampler_name not in ("DDIM", "PLMS", "UniPC")

        if IS_NEO:
            self.tokenizer = (
                p.sd_model.text_processing_engine_l.tokenize_line
                if self.is_xl
                else p.sd_model.text_processing_engine.tokenize_line
            )
        else:
            self.tokenizer = (
                p.sd_model.conditioner.embedders[0].tokenize_line
                if self.is_xl
                else p.sd_model.cond_stage_model.tokenize_line
            )

        nip = self._getScheduledNegPip(p.prompts, p.steps)
        pin = self._getScheduledNegPip(p.negative_prompts, p.steps)

        self.conds_all = self._calc_conds(p, nip)
        self.unconds_all = self._calc_conds(p, pin)

        hr_steps: int = getattr(p, "hr_second_pass_steps", 0) or p.steps

        if self.has_hr_p:
            hr_nip = self._getScheduledNegPip(p.hr_prompts, hr_steps)
            self.hr_conds_all = self._calc_conds(p, hr_nip)

        if self.has_hr_n:
            hr_pin = self._getScheduledNegPip(p.hr_negative_prompts, hr_steps)
            self.hr_unconds_all = self._calc_conds(p, hr_pin)

        def calcChunks(a: int, b: int) -> int:
            return a // b if a % b == 0 else a // b + 1

        positive_prompt = p.hr_prompts[0] if self.is_hr and self.has_hr_p else p.prompts[0]
        negative_prompt = (
            p.hr_negative_prompts[0]
            if self.is_hr and self.has_hr_n
            else p.negative_prompts[0]
        )

        self.c_len = calcChunks(self.tokenizer(positive_prompt)[1], 75)
        self.uc_len = calcChunks(self.tokenizer(negative_prompt)[1], 75)

        patch_sd_negpip(self, NegPiP)
        reset_prompt_cache(p)
        p.extra_generation_params["NegPiP"] = True
        self.active = True

        if len(self.conds_all[0][0][1]) > 0:
            print(f"NegPiP Enable (Positive: {self.conds_all[0][0][1][0][1]})")
        if len(self.unconds_all[0][0][1]) > 0:
            print(f"NegPiP Enable (Negative: {self.unconds_all[0][0][1][0][1]})")

    def _configure_for_current_model(
        self,
        p: "StableDiffusionProcessing",
        *,
        entering_hr: bool = False,
    ):
        self._clear_runtime_state()
        self.is_hr = entering_hr
        self._unpatch_all()

        if self._current_mode_signature(p)[0] == "anima":
            self._enable_anima(p)
        else:
            self._enable_sd(p)

        self.active_checkpoint_signature = self._current_checkpoint_signature(p)
        self.active_processing = p

    def reset(self):
        self._clear_runtime_state()
        self._unpatch_all()

    def title(self):
        return "NegPiP"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        return []

    def process_batch(
        self,
        p: "StableDiffusionProcessing",
        *args,
        **kwargs,
    ):
        self.reset()

        if not any_negative(p):
            return

        if not _verify_ext(p):
            print("NegPiP Disabled")
            return

        print(
            f"NegPiP process_batch: mode={self._current_mode_signature(p)[0]} | "
            f"{self._debug_context(p)}"
        )
        self._configure_for_current_model(p)

    def postprocess(self, *args, **kwargs):
        self.reset()

    def before_image_saved(self, params: ImageSaveParams):
        if not IS_NEO or not self.active or params.p is not self.active_processing:
            return
        correct_jpeg_infotext(
            params,
            self.active_processing,
            save_prompt_comments=shared.opts.save_prompt_comments,
        )

    def before_hr(self, p, *args):
        self.is_hr = True

        if not self.active:
            print(f"NegPiP before_hr skipped: inactive | {self._debug_context(p)}")
            return

        current_mode = self._current_mode_signature(p)
        active_mode = ("anima", False) if self.is_anima else ("sd", self.is_xl)
        current_checkpoint = self._current_checkpoint_signature(p)
        checkpoint_changed = current_checkpoint != self.active_checkpoint_signature

        print(
            "NegPiP before_hr: "
            f"active_mode={active_mode[0]}, current_mode={current_mode[0]} | "
            f"{self._debug_context(p)}"
        )

        if current_mode == active_mode and not checkpoint_changed:
            return

        if active_mode == ("anima", False) and current_mode == ("sd", True):
            total_changed = 0
            for attr_name in ("hr_prompts", "hr_negative_prompts", "all_hr_prompts", "all_hr_negative_prompts"):
                prompts = getattr(p, attr_name, None)
                updated, changed = self._clamp_round_prompt_weights(prompts)
                if changed > 0:
                    setattr(p, attr_name, updated)
                    total_changed += changed

            if total_changed > 0:
                print(
                    "NegPiP Clamp hires round weights for anima -> SDXL "
                    f"(updated: {total_changed})"
                )

        print(
            "NegPiP Reinitialize for hires "
            f"({active_mode[0]} -> {current_mode[0]}, "
            f"checkpoint_changed={checkpoint_changed})"
        )
        self._configure_for_current_model(p, entering_hr=True)

        # Work around the hires callback order by rebuilding hr conds after
        # NegPiP has (re)configured the active hires model.
        if hasattr(p, "calculate_hr_conds"):
            p.hr_c = None
            p.hr_uc = None
            p.calculate_hr_conds()
            print("NegPiP Rebuild hires conds after reinitialize")

    def denoiser_callback(self, params: CFGDenoiserParams):
        if (not self.active) or self.is_anima:
            return

        conds_list = []
        tokens_list = []

        if self.is_hr and self.has_hr_p:
            conds = self.hr_conds_all
        else:
            conds = self.conds_all

        if conds is not None:
            for step, regions in conds[0]:
                if step >= params.sampling_step + 2:
                    for conds, tokens in regions:
                        conds_list.append(conds)
                        tokens_list.append(tokens)
                    break
            self.conds = conds_list
            self.c_tokens = tokens_list

        unconds_list = []
        uc_tokens_list = []

        if self.is_hr and self.has_hr_n:
            unconds = self.hr_unconds_all
        else:
            unconds = self.unconds_all

        if unconds is not None:
            for step, regions in unconds[0]:
                if step >= params.sampling_step + 2:
                    for unconds, uc_tokens in regions:
                        unconds_list.append(unconds)
                        uc_tokens_list.append(uc_tokens)
                        break
            self.unconds = unconds_list
            self.uc_tokens = uc_tokens_list

    def _getScheduledNegPip(
        self,
        prompts: list[str],
        steps: list[int],
    ) -> list[list[tuple[int, list[tuple[str, float]]]]]:
        """extract the prompts with negative weights"""

        output = []

        scheduled = get_learned_conditioning_prompt_schedules(prompts, steps)
        for i, batch_schedule in enumerate(scheduled):
            stepout = []

            for step, prompt in batch_schedule:
                neg_matches: list[str] = re.findall(NEG_PATTERN, prompt)
                neg_targets = []

                for minusmatch in neg_matches:
                    prompts[i] = prompts[i].replace(minusmatch, "")
                    neg_targets.append(minusmatch.strip("(").strip(")"))

                neg_targets: list[tuple[str, str]] = [x.split(":") for x in neg_targets]
                text_weights: list[tuple[str, float]] = []

                for text, weight in neg_targets:
                    if text.strip() in ("BREAK", "AND", "ADDCOL", "ADDROW"):
                        continue
                    if (weight := float(weight)) < 0.0:
                        text_weights.append((text, weight))

                stepout.append((step, text_weights))

            output.append(stepout)

        return output

    def _cond_dealer(
        self, p: "StableDiffusionProcessing", target: tuple[str, float]
    ) -> tuple[torch.Tensor, int]:
        conds = []

        input = SdConditioning(
            [f"({target[0]}:{-target[1]})"],
            width=p.width,
            height=p.height,
        )

        cond = get_learned_conditioning(p.sd_model, input, p.steps)

        _, token_len = self.tokenizer(target[0])

        conds.append(
            cond[0][0].cond[1 : token_len + 2, :]
            if not self.is_xl
            else cond[0][0].cond["crossattn"][1 : token_len + 2, :]
        )

        conds = torch.cat(conds, 0).unsqueeze(0)
        return conds.repeat(self.batch_size, 1, 1), conds.shape[1]

    def _calc_conds(
        self,
        p: "StableDiffusionProcessing",
        targetlist: list[list[tuple[int, list[tuple[str, float]]]]],
    ) -> list[list[tuple[int, list[tuple[torch.Tensor, int]]]]]:
        outconds = []
        for batch in targetlist:
            stepconds = []
            for step, regions in batch:
                regionconds = []
                for targets in regions:
                    conds, c_tokens = self._cond_dealer(p, targets)
                    regionconds.append((conds, c_tokens))
                stepconds.append((step, regionconds))
            outconds.append(stepconds)
        return outconds
