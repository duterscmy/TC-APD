"""lm-eval entry point for the WINO baseline (Hong et al., 2025).

WINO needs LLaDA's modeling code with explicit ``position_ids`` support. Build
such a model directory once with ``bash baselines/wino/prepare_wino_model.sh``
and pass it as ``model_path``. Run this file from the repository root.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lm_eval.__main__ import cli_evaluate  # noqa: E402
from lm_eval.api.registry import register_model  # noqa: E402

import eval_llada  # noqa: E402  (registers llada_dist and provides the harness)
from generate_wino import generate as generate_wino  # noqa: E402


@register_model("llada_wino")
class LLaDAWinoHarness(eval_llada.LLaDAEvalHarness):
    def __init__(self, threshold=0.6, threshold_back=0.9, **kwargs):
        kwargs.setdefault("decoder", "standard")
        super().__init__(**kwargs)
        self.decoder = "wino"
        self.wino_threshold = float(threshold)
        self.wino_threshold_back = float(threshold_back)

    def _generate(self, prompt, constraints):
        return generate_wino(
            self.model,
            prompt,
            gen_length=self.gen_length,
            block_length=self.block_length,
            temperature=0.0,
            mask_id=self.mask_id,
            threshold=self.wino_threshold,
            threshold_back=self.wino_threshold_back,
        )


if __name__ == "__main__":
    eval_llada.set_seed(1234)
    cli_evaluate()
