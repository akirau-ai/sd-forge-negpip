import unittest
from types import SimpleNamespace

from lib_negpip.infotext import (
    correct_jpeg_infotext,
    is_jpeg_filename,
    replace_infotext_prompts,
)


class InfotextPromptReplacementTests(unittest.TestCase):
    def test_replaces_prompt_header_and_preserves_hires_parameters(self):
        infotext = (
            "mutated prompt\n"
            "Negative prompt: mutated negative\n"
            "Steps: 20, Sampler: Euler, Seed: 42, Size: 1024x1024, "
            'Hires prompt: "expanded prompt"'
        )

        result = replace_infotext_prompts(
            infotext,
            "expanded prompt",
            "expanded negative",
            42,
        )

        self.assertEqual(
            result,
            "expanded prompt\n"
            "Negative prompt: expanded negative\n"
            "Steps: 20, Sampler: Euler, Seed: 42, Size: 1024x1024, "
            'Hires prompt: "expanded prompt"',
        )

    def test_supports_multiline_prompts(self):
        infotext = (
            "old\n"
            "Negative prompt: old negative\n"
            "Steps: 20, Sampler: Euler, Seed: 7, Size: 1024x1024"
        )

        result = replace_infotext_prompts(
            infotext,
            "line one\nline two",
            "negative one\nnegative two",
            7,
        )

        self.assertTrue(result.startswith("line one\nline two\nNegative prompt: negative one\nnegative two\n"))

    def test_skips_metadata_for_a_different_seed(self):
        infotext = "grid prompt\nSteps: 20, Sampler: Euler, Seed: 1, Size: 1024x1024"

        result = replace_infotext_prompts(infotext, "current image prompt", "", 2)

        self.assertEqual(result, infotext)

    def test_skips_unrecognized_infotext(self):
        infotext = "prompt without generation parameters"

        result = replace_infotext_prompts(infotext, "replacement", "", 1)

        self.assertEqual(result, infotext)

    def test_recognizes_jpeg_extensions_only(self):
        self.assertTrue(is_jpeg_filename("output.JPG"))
        self.assertTrue(is_jpeg_filename("output.jpeg"))
        self.assertFalse(is_jpeg_filename("output.png"))
        self.assertFalse(is_jpeg_filename("output.webp"))

    def test_corrects_the_current_batch_image_metadata(self):
        processing = SimpleNamespace(
            iteration=1,
            batch_index=0,
            batch_size=2,
            all_prompts=["p0", "p1", "p2", "p3"],
            all_negative_prompts=["n0", "n1", "n2", "n3"],
            all_seeds=[10, 11, 12, 13],
        )
        params = SimpleNamespace(
            p=processing,
            filename="sample.jpeg",
            pnginfo={
                "parameters": (
                    "mutated\nNegative prompt: changed\n"
                    "Steps: 20, Sampler: Euler, Seed: 12, Size: 1024x1024"
                )
            },
        )

        changed = correct_jpeg_infotext(params, processing)

        self.assertTrue(changed)
        self.assertTrue(params.pnginfo["parameters"].startswith("p2\nNegative prompt: n2\n"))

    def test_does_not_correct_a_grid_with_a_different_seed(self):
        processing = SimpleNamespace(
            iteration=1,
            batch_index=1,
            batch_size=2,
            all_prompts=["p0", "p1", "p2", "p3"],
            all_negative_prompts=["n0", "n1", "n2", "n3"],
            all_seeds=[10, 11, 12, 13],
        )
        original = "grid prompt\nSteps: 20, Sampler: Euler, Seed: 10, Size: 1024x1024"
        params = SimpleNamespace(
            p=processing,
            filename="grid.jpeg",
            pnginfo={"parameters": original},
        )

        changed = correct_jpeg_infotext(params, processing)

        self.assertFalse(changed)
        self.assertEqual(params.pnginfo["parameters"], original)


if __name__ == "__main__":
    unittest.main()
