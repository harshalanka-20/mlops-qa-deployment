"""Inference adapters behind a common extractive-QA contract."""
from dataclasses import dataclass
from collections.abc import Mapping
from threading import Lock
import math

from .config import Settings
from .fixtures import EXAMPLES


class InputValidationError(ValueError):
    """Input incompatible with the configured model."""


@dataclass(frozen=True)
class Answer:
    answer: str = ""
    start: int | None = None
    end: int | None = None
    score: float | None = None


def span_answer(context, text, start=None, end=None, score=None):
    """Require the returned answer to be an exact span of the input passage."""
    if score is not None:
        score = float(score)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid score")
    if not text:
        return Answer(score=score)
    if not isinstance(text, str):
        raise ValueError("Invalid answer type")
    if start is None and end is None:
        start = context.find(text)
        end = start + len(text)
    if (type(start) is not int or type(end) is not int or
            not 0 <= start < end <= len(context) or context[start:end] != text):
        raise ValueError("Answer is not an exact context span")
    return Answer(text, start, end, score)


class FixtureEngine:
    """Deterministic contract test; supports only the documented examples."""
    name = "built-in-fixtures"
    loaded = True

    def answer(self, context, question):
        text = next((a for c, q, a in EXAMPLES if context == c and question == q), "")
        return span_answer(context, text)


def best_span(start_logits, end_logits, offsets, sequence_ids, null_index, max_tokens=30):
    """Select the highest-scoring valid context span in a tokenized window.

    Return (score, character_start, character_end), plus the null score.
    This calculation is independent of PyTorch and tested without model weights.
    """
    if not (len(start_logits) == len(end_logits) == len(offsets) == len(sequence_ids)):
        raise ValueError("Mismatched token arrays")
    null_score = float(start_logits[null_index] + end_logits[null_index])
    best = None
    for i, (a, b) in enumerate(offsets):
        if sequence_ids[i] != 1 or b <= a:
            continue
        for j in range(i, min(i+max_tokens, len(offsets))):
            if sequence_ids[j] != 1:
                break
            c, d = offsets[j]
            if d <= c or d <= a:
                continue
            candidate = (float(start_logits[i] + end_logits[j]), int(a), int(d))
            if best is None or candidate[0] > best[0]:
                best = candidate
    return best, null_score


class LocalEngine:
    """Lazy, serialized BERT inference using current AutoModel APIs."""
    def __init__(self, settings: Settings):
        self.name = settings.model
        self.device_setting = settings.device
        self.loaded = False
        self._lock = Lock()

    def _load(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForQuestionAnswering
        device = self.device_setting
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        self._tokenizer = AutoTokenizer.from_pretrained(self.name, use_fast=True,
                                                        trust_remote_code=False)
        if not self._tokenizer.is_fast:
            raise RuntimeError("A fast tokenizer is required")
        self._model = AutoModelForQuestionAnswering.from_pretrained(
            self.name, trust_remote_code=False, use_safetensors=True).to(device).eval()
        self._torch, self._device = torch, device
        self.loaded = True

    def answer(self, context, question):
        with self._lock:
            if not self.loaded:
                self._load()
            tok = self._tokenizer
            # Reject exceptionally long tokenized questions before overflow processing.
            if len(tok(question, add_special_tokens=False)["input_ids"]) > 128:
                raise InputValidationError("Question exceeds 128 tokens")
            encoded = tok(question, context, truncation="only_second", max_length=384,
                          stride=96, return_overflowing_tokens=True,
                          return_offsets_mapping=True, padding=True, return_tensors="pt")
            best, min_null = None, math.inf
            model_keys = [k for k in tok.model_input_names if k in encoded]
            with self._torch.inference_mode():
                # Bound the batch size to keep long passages feasible on CPU/GPU.
                for lo in range(0, len(encoded["input_ids"]), 4):
                    hi = lo + 4
                    outputs = self._model(**{k: encoded[k][lo:hi].to(self._device)
                                             for k in model_keys})
                    for pos, (starts, ends) in enumerate(zip(outputs.start_logits.cpu().tolist(),
                                                               outputs.end_logits.cpu().tolist())):
                        row = lo + pos
                        ids = encoded["input_ids"][row].tolist()
                        cls_idx = ids.index(tok.cls_token_id)
                        candidate, null = best_span(starts, ends,
                            encoded["offset_mapping"][row].tolist(),
                            encoded.sequence_ids(row), cls_idx)
                        min_null = min(min_null, null)
                        if candidate is not None and (best is None or candidate[0] > best[0]):
                            best = candidate
            # Uncalibrated SQuAD2-style comparison with CLS null score.
            if best is None or best[0] <= min_null:
                return Answer()
            _, start, end = best
            return span_answer(context, context[start:end], start, end)


class RemoteEngine:
    """Hosted QA via Hugging Face; no inference request during construction."""
    def __init__(self, settings: Settings):
        self.name = settings.api_model
        self._token = settings.hf_token

    @property
    def loaded(self):
        # Configuration availability, not verification of the remote provider.
        return bool(self._token)

    def answer(self, context, question):
        if not self._token:
            raise RuntimeError("HF_TOKEN is not configured")
        from huggingface_hub import InferenceClient
        client = InferenceClient(model=self.name, token=self._token,
                                 provider="hf-inference", timeout=45)
        result = client.question_answering(question=question, context=context)
        return normalize_remote_answer(context, result)


def normalize_remote_answer(context, result):
    """Handle mapping and typed HF client responses."""
    def field(name, default=None):
        return result.get(name, default) if isinstance(result, Mapping) else getattr(result, name, default)
    text = field("answer")
    if text is None:
        raise ValueError("Provider response missing answer")
    return span_answer(context, text, field("start"), field("end"), field("score"))


def make_engine(settings):
    if settings.mode == "fixture":
        return FixtureEngine()
    if settings.mode == "local":
        return LocalEngine(settings)
    return RemoteEngine(settings)
