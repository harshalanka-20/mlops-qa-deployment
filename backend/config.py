"""Environment-based configuration; credentials never appear in repr/logs."""
import os
from dataclasses import dataclass, field

DEFAULT_MODEL = "deepset/bert-base-uncased-squad2"
MODES = ("fixture", "local", "api")


@dataclass(frozen=True)
class Settings:
    mode: str = "fixture"
    model: str = DEFAULT_MODEL
    api_model: str = DEFAULT_MODEL
    device: str = "auto"
    hf_token: str = field(default="", repr=False)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError("QA_MODE must be fixture, local or api")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("QA_DEVICE must be auto, cpu or cuda")
        if not self.model or not self.api_model:
            raise ValueError("Model identifiers cannot be empty")

    @classmethod
    def from_env(cls):
        return cls(mode=os.getenv("QA_MODE", "fixture").strip().lower(),
                   model=os.getenv("QA_MODEL", DEFAULT_MODEL).strip(),
                   api_model=os.getenv("QA_API_MODEL", DEFAULT_MODEL).strip(),
                   device=os.getenv("QA_DEVICE", "auto").strip().lower(),
                   hf_token=os.getenv("HF_TOKEN", "").strip())
