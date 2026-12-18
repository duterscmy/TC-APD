"""lm-evaluation-harness adapter for LLaDA with TC-APD and baseline decoders.

Select the decoding method with ``decoder=<name>`` inside ``--model_args``:

    standard              256-step block-wise diffusion decoding (reference)
    fixed_apd             adaptive parallel decoding with one global threshold
    tc_apd                TC-APD: token-level calibrated thresholds (ours)
    soar                  SOAR baseline
    soar_tc_apd           SOAR + TC-APD               (Appendix B.2, Table A4)
    dynamic_dllm          Dynamic-DLLM baseline
    dynamic_dllm_tc_apd   Dynamic-DLLM + TC-APD       (Appendix B.3, Table A5)
    prophet               Prophet baseline (early answer commitment)
    osdt                  OSDT baseline (one-shot dynamic thresholding)

WINO and Learn2PD need their own model definitions and live in
``baselines/wino`` and ``baselines/learn2pd``.

Every decoder prints ``Model forward calls: <NFE>`` once per sample; use
``tools/summarize.py`` to aggregate accuracy, NFE and speedup.
"""

import random

import accelerate
import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset
from lm_eval.__main__ import cli_evaluate
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from tc_apd import DecodeConfig, TokenThresholdTable, decode


DECODERS = (
    "standard",
    "fixed_apd",
    "tc_apd",
    "soar",
    "soar_tc_apd",
    "dynamic_dllm",
    "dynamic_dllm_tc_apd",
    "prophet",
    "osdt",
)
TABLE_DECODERS = {"tc_apd", "soar_tc_apd", "dynamic_dllm_tc_apd"}
# Baselines whose original evaluation stopped at the first matching stop
# sequence (in task order); the TC-APD family splits on every stop sequence.
FIRST_STOP_ONLY = {"soar", "dynamic_dllm", "prophet", "osdt", "wino"}


def _parse_constraints(text: str, tokenizer) -> dict:
    """Parse ``"100:The|101:answer"`` into ``{generation_position: token_id}``."""
    constraints = {}
    if text is None or text.strip() == "":
        return constraints
    for part in text.split("|"):
        if ":" not in part:
            continue
        pos_str, word = part.split(":", 1)
        try:
            pos = int(pos_str.strip())
        except ValueError:
            continue
        ids = tokenizer.encode(" " + word.strip(), add_special_tokens=False)
        for i, tid in enumerate(ids):
            constraints[pos + i] = tid
    return constraints


def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _as_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().strip("'\"").lower() in ("1", "true", "yes", "y", "t")


@register_model("llada_dist")
class LLaDAEvalHarness(LM):
    def __init__(
        self,
        model_path="",
        mask_id=126336,
        max_length=4096,
        batch_size=32,
        mc_num=128,
        is_check_greedy=True,
        cfg=0.0,
        steps=256,
        gen_length=256,
        block_length=32,
        temperature=0.0,
        remasking="low_confidence",
        device="cuda",
        tokenizer_path="",
        quantized=False,
        decoder="standard",
        **kwargs,
    ):
        super().__init__()

        accelerator = accelerate.Accelerator()
        self.accelerator = accelerator if accelerator.num_processes > 1 else None

        quantized = _as_bool(quantized)
        self.device = torch.device(device)
        model_kwargs = {}
        if self.accelerator is not None:
            model_kwargs["device_map"] = {"": f"{self.accelerator.device}"}
        elif quantized:
            # Packed GPTQ modules must be dispatched while loading.
            model_kwargs["device_map"] = {"": device}

        self.model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            **model_kwargs,
        )
        self.model.eval()

        if self.accelerator is not None:
            self.model = self.accelerator.prepare(self.model)
            self.device = torch.device(f"{self.accelerator.device}")
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else:
            if not quantized:
                self.model = self.model.to(device)
            self._rank = 0
            self._world_size = 1

        self.mask_id = mask_id
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path or model_path, trust_remote_code=True
        )

        self.mc_num = mc_num
        self.batch_size = int(batch_size)
        assert mc_num % self.batch_size == 0
        self.sampling_eps = 0.0
        self.max_length = max_length
        self.is_check_greedy = is_check_greedy

        self.cfg = float(cfg)
        self.steps = int(steps)
        self.gen_length = int(gen_length)
        self.block_length = int(block_length)
        self.temperature = float(temperature)
        self.remasking = remasking

        # ---------------- decoder selection ----------------
        self.decoder = str(decoder).strip().lower()
        if self.decoder not in DECODERS:
            raise ValueError(f"Unsupported decoder={decoder!r}; choose from {DECODERS}")

        # Write every intermediate candidate to the log (calibration only).
        self.print_detail_log = _as_bool(kwargs.pop("print_detail_log", False))

        # Fixed APD / TC-APD thresholds.
        self.confidence_threshold = float(kwargs.pop("confidence_threshold", 0.9))
        self.threshold_path = kwargs.pop("threshold_path", "")
        self.max_threshold = float(kwargs.pop("max_threshold", 0.9))
        self.min_threshold = float(kwargs.pop("min_threshold", 0.01))
        raw_default = kwargs.pop("default_threshold", None)
        self.default_threshold = 0.9 if raw_default is None else float(raw_default)
        self.min_parallel_tokens = int(kwargs.pop("min_parallel_tokens", 1))
        self.max_parallel_tokens = int(kwargs.pop("max_parallel_tokens", 100))

        # SOAR.
        self.max_beam_size = int(kwargs.pop("max_beam_size", 2))

        # Dynamic-DLLM (+ TC-APD).
        self.pd_alpha = kwargs.pop("pd_alpha", None)
        self.pd_beta = kwargs.pop("pd_beta", None)

        # Prophet.
        self.constraints_text = kwargs.pop("constraints_text", "")
        self.answer_length = int(kwargs.pop("answer_length", 5))
        self.early_threshold = float(kwargs.pop("early_threshold", 7.5))
        self.mid_threshold = float(kwargs.pop("mid_threshold", 5.0))
        self.late_threshold = float(kwargs.pop("late_threshold", 2.5))

        # OSDT.
        self.osdt_threshold_cap = float(kwargs.pop("osdt_threshold_cap", 0.75))
        self.osdt_epsilon_ratio = float(kwargs.pop("osdt_epsilon_ratio", 0.20))
        self._osdt_reference = None

        # lm-eval may forward generic options (e.g. max_batch_size); warn on
        # anything else so that typos in --model_args do not pass silently.
        unknown = sorted(k for k in kwargs if k not in {"max_batch_size", "dtype"})
        if unknown:
            print(f"[WARN] Ignoring unknown model_args: {unknown}")

        self.threshold_table = None
        if self.decoder in TABLE_DECODERS:
            if not str(self.threshold_path).strip():
                raise ValueError(f"decoder={self.decoder} requires threshold_path=<table.json>")
            self.threshold_table = TokenThresholdTable.load(
                self.threshold_path,
                default_threshold=None if raw_default is None else self.default_threshold,
            )
            self.default_threshold = self.threshold_table.default_threshold

        if self.rank == 0:
            print("====== LLaDA Harness Decoding Config ======")
            print(f"decoder: {self.decoder}")
            print(f"gen_length/steps/block_length: {self.gen_length}/{self.steps}/{self.block_length}")
            if self.decoder == "fixed_apd":
                print(f"confidence_threshold: {self.confidence_threshold}")
            if self.threshold_table is not None:
                print(f"threshold_path: {self.threshold_path}")
                print(f"loaded token thresholds: {len(self.threshold_table.thresholds)}")
                print(f"default/min/max threshold: {self.default_threshold}/{self.min_threshold}/{self.max_threshold}")
            print("==========================================")

    # ------------------------------------------------------------------
    # lm-eval plumbing
    # ------------------------------------------------------------------
    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    @property
    def tokenizer_name(self) -> str:
        return str(getattr(self.tokenizer, "name_or_path", "LLaDA-tokenizer"))

    def chat_template(self, chat_template=False):
        if chat_template is False or chat_template is None:
            return None
        template = getattr(self.tokenizer, "chat_template", None)
        if isinstance(template, dict):
            if isinstance(chat_template, str):
                return template[chat_template]
            if "default" in template:
                return template["default"]
            raise ValueError("Tokenizer has multiple chat templates but no default")
        return template

    def apply_chat_template(self, chat_history, add_generation_prompt=True) -> str:
        return self.tokenizer.apply_chat_template(
            chat_history, tokenize=False, add_generation_prompt=add_generation_prompt
        )

    def _forward_process(self, batch, prompt_index):
        b, l = batch.shape
        target_len = (l - prompt_index.sum()).item()
        k = torch.randint(1, target_len + 1, (), device=batch.device)
        x = torch.round(torch.linspace(float(k), k + (b - 1) * (target_len / b), steps=b, device=batch.device)).long()
        x = ((x - 1) % target_len) + 1
        assert x.min() >= 1 and x.max() <= target_len
        indices = torch.arange(target_len, device=batch.device).repeat(b, 1)
        is_mask = indices < x.unsqueeze(1)
        for i in range(b):
            is_mask[i] = is_mask[i][torch.randperm(target_len)]
        is_mask = torch.cat((torch.zeros(b, prompt_index.sum(), dtype=torch.bool, device=batch.device), is_mask), dim=1)
        noisy_batch = torch.where(is_mask, self.mask_id, batch)
        return noisy_batch, (x / target_len).unsqueeze(1).repeat(1, l)

    @torch.no_grad()
    def get_logits(self, batch, prompt_index):
        if self.cfg > 0.0:
            assert len(prompt_index) == batch.shape[1]
            prompt_index = prompt_index.unsqueeze(0).repeat(batch.shape[0], 1)
            un_batch = batch.clone()
            un_batch[prompt_index] = self.mask_id
            batch = torch.cat([batch, un_batch])
        logits = self.model(batch).logits
        if self.cfg > 0.0:
            logits, un_logits = torch.chunk(logits, 2, dim=0)
            logits = un_logits + (self.cfg + 1) * (logits - un_logits)
        return logits[:, : batch.shape[1]]

    @torch.no_grad()
    def get_loglikelihood(self, prefix, target):
        seq = torch.concatenate([prefix, target])[None, :]
        seq = seq.repeat((self.batch_size, 1)).to(self.device)
        prompt_index = torch.arange(seq.shape[1], device=self.device) < len(prefix)
        loss_acc = []
        for _ in range(self.mc_num // self.batch_size):
            perturbed_seq, p_mask = self._forward_process(seq, prompt_index)
            mask_indices = perturbed_seq == self.mask_id
            logits = self.get_logits(perturbed_seq, prompt_index)
            loss = F.cross_entropy(logits[mask_indices], seq[mask_indices], reduction="none") / p_mask[mask_indices]
            loss_acc.append((loss.sum() / self.batch_size).item())
        return -sum(loss_acc) / len(loss_acc)

    @torch.no_grad()
    def suffix_greedy_prediction(self, prefix, target):
        if not self.is_check_greedy:
            return False
        seq = torch.full((1, len(prefix) + len(target)), self.mask_id, device=self.device)
        prompt_index = torch.arange(seq.shape[1], device=self.device) < len(prefix)
        prefix, target = prefix.to(self.device), target.to(self.device)
        seq[0, : len(prefix)] = prefix
        for _ in range(len(target)):
            mask_index = seq == self.mask_id
            logits = self.get_logits(seq, prompt_index)[mask_index]
            x0 = torch.argmax(logits, dim=-1)
            p = torch.softmax(logits.to(torch.float32), dim=-1)
            confidence = torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)).squeeze(dim=-1)
            _, index = torch.sort(confidence, descending=True)
            x0[index[1:]] = self.mask_id
            seq[mask_index] = x0.clone()
        return torch.all(target == seq[0, len(prefix):])

    def _encode_pair(self, context, continuation):
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]
        whole_enc = self.tokenizer(context + continuation)["input_ids"]
        context_enc = self.tokenizer(context)["input_ids"]
        return context_enc, whole_enc[len(context_enc):]

    def loglikelihood(self, requests):
        def _tokenize(e):
            prefix, target = self._encode_pair(e["prefix"], e["target"])
            return {"prefix_text": e["prefix"], "target_text": e["target"], "prefix": prefix, "target": target}

        ds = Dataset.from_list([{"prefix": req.args[0], "target": req.args[1]} for req in requests])
        ds = ds.map(_tokenize).with_format("torch")
        assert max(len(x["prefix"]) + len(x["target"]) for x in ds) <= 4096
        out = []
        with torch.no_grad():
            for elem in tqdm(ds, desc="Computing likelihood..."):
                ll = self.get_loglikelihood(elem["prefix"], elem["target"])
                greedy = self.suffix_greedy_prediction(elem["prefix"], elem["target"])
                out.append((ll, 1.0 if greedy else 0.0))
        torch.cuda.empty_cache()
        return out

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def _generate(self, prompt, constraints):
        common = dict(
            steps=self.steps,
            gen_length=self.gen_length,
            block_length=self.block_length,
            temperature=self.temperature,
            remasking=self.remasking,
            mask_id=self.mask_id,
        )

        if self.decoder in {"standard", "fixed_apd", "tc_apd"}:
            result = decode(
                self.model,
                prompt,
                DecodeConfig(
                    mode=self.decoder,
                    cfg_scale=self.cfg,
                    confidence_threshold=self.confidence_threshold,
                    default_threshold=self.default_threshold,
                    min_threshold=self.min_threshold,
                    max_threshold=self.max_threshold,
                    min_parallel_tokens=self.min_parallel_tokens,
                    max_parallel_tokens=self.max_parallel_tokens,
                    collect_traces=self.print_detail_log,
                    **common,
                ),
                threshold_table=self.threshold_table,
                constraints=constraints,
            )
            result.print_report(include_traces=self.print_detail_log)
            return result.sequences

        if self.decoder == "soar":
            from tc_apd.integrations.soar import generate as generate_soar

            return generate_soar(self.model, prompt, cfg_scale=self.cfg,
                                 max_beam_size=self.max_beam_size, **common)

        if self.decoder == "soar_tc_apd":
            from tc_apd.integrations.soar import generate_soar_tc_apd

            return generate_soar_tc_apd(
                self.model,
                prompt,
                threshold_dict=dict(self.threshold_table.thresholds),
                cfg_scale=self.cfg,
                max_threshold=self.max_threshold,
                min_threshold=self.min_threshold,
                default_threshold=self.default_threshold,
                min_parallel_tokens=self.min_parallel_tokens,
                max_parallel_tokens=self.max_parallel_tokens,
                max_beam_size=self.max_beam_size,
                **common,
            )

        if self.decoder == "dynamic_dllm":
            from tc_apd.integrations.dynamic_dllm import generate_pd

            extra = {}
            if self.pd_alpha is not None:
                extra["alpha"] = float(self.pd_alpha)
            if self.pd_beta is not None:
                extra["beta"] = float(self.pd_beta)
            return generate_pd(self.model, prompt, cfg_scale=self.cfg, **common, **extra)

        if self.decoder == "dynamic_dllm_tc_apd":
            from tc_apd.integrations.dynamic_dllm import generate_pd_tc_apd

            return generate_pd_tc_apd(
                self.model,
                prompt,
                self.threshold_table,
                alpha=0.001 if self.pd_alpha is None else float(self.pd_alpha),
                beta=0.0008 if self.pd_beta is None else float(self.pd_beta),
                default_threshold=self.default_threshold,
                min_threshold=self.min_threshold,
                max_threshold=self.max_threshold,
                **common,
            )

        if self.decoder == "prophet":
            from baselines.prophet import generate as generate_prophet

            answer_start_pos = None
            if constraints:
                answer_start_pos = prompt.shape[1] + max(constraints.keys()) + 2
            generated, _ = generate_prophet(
                self.model,
                prompt,
                cfg_scale=self.cfg,
                constraints=constraints,
                analyze_gap=True,
                answer_start_pos=answer_start_pos,
                tokenizer=self.tokenizer,
                early_exit_thresholds={
                    "early": self.early_threshold,
                    "mid": self.mid_threshold,
                    "late": self.late_threshold,
                },
                **common,
            )
            return generated

        if self.decoder == "osdt":
            from baselines.osdt import generate as generate_osdt

            if self._osdt_reference is None:
                # OSDT calibrates its threshold schedule from the first problem.
                _, _, self._osdt_reference = generate_osdt(
                    self.model, self.tokenizer, prompt=prompt,
                    gen_length=self.gen_length, block_length=self.block_length,
                    steps=self.steps, temperature=0.0, cfg_scale=0.0,
                )
            generated, _, _ = generate_osdt(
                self.model, self.tokenizer, prompt=prompt,
                gen_length=self.gen_length, block_length=self.block_length,
                dynamic_mode="block", threshold_metric="q1",
                decoding_strategy="threshold", decoding_factor=1.0,
                reference_confidence_data=self._osdt_reference,
                temperature=0.0, remasking="low_confidence",
                threshold_cap=self.osdt_threshold_cap,
                epsilon_ratio=self.osdt_epsilon_ratio,
            )
            return generated

        raise AssertionError(self.decoder)

    def generate_until(self, requests: list[Instance]):
        out = []
        constraints = (
            _parse_constraints(self.constraints_text, self.tokenizer)
            if self.constraints_text
            else None
        )
        for req_idx, req in enumerate(tqdm(requests, desc="Generating...")):
            question_text = req.args[0]
            request_kwargs = req.args[1] if len(req.args) > 1 else {}
            stop_tokens = request_kwargs.get("until", []) or []

            input_ids = self.tokenizer(question_text)["input_ids"]
            prompt = torch.tensor(input_ids, dtype=torch.long, device=self.device).unsqueeze(0)

            generated = self._generate(prompt, constraints)

            answer = self.tokenizer.decode(generated[0][prompt.shape[1]:], skip_special_tokens=False)
            for stop_seq in stop_tokens:
                if stop_seq and stop_seq in answer:
                    answer = answer.split(stop_seq)[0]
                    if self.decoder in FIRST_STOP_ONLY:
                        break
            answer = self.tokenizer.decode(self.tokenizer(answer)["input_ids"], skip_special_tokens=True)
            out.append(answer)

            if self.rank == 0:
                print(f"[LOG][Index] {req_idx}")
                print(f"[LOG][Prompt] {question_text}")
                print(f"[LOG][Answer] {answer}\n")
            if self.accelerator is not None:
                self.accelerator.wait_for_everyone()
        return out


if __name__ == "__main__":
    set_seed(1234)
    cli_evaluate()
