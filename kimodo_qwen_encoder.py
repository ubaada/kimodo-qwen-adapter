"""Drop-in Qwen3-Embedding-0.6B text encoder for NVIDIA Kimodo (single-file adapter loader)."""

import json
from pathlib import Path
from typing import Optional, Union

from huggingface_hub import hf_hub_download
import numpy as np
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class KimodoProjector(nn.Module):
    """MLP mapping L2-normalized Qwen3-Embedding-0.6B (1024-d) into Kimodo LLM2Vec (4096-d)."""

    def __init__(self, in_dim: int = 1024, hidden_dim: int = 2048, out_dim: int = 4096, dropout: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


class QwenKimodoEncoder(nn.Module):
    """Drop-in replacement for kimodo.model.LLM2VecEncoder (~1.25 GB VRAM vs ~16 GB)."""

    def __init__(
        self,
        backbone: nn.Module,
        tokenizer,
        projector: KimodoProjector,
        device: str = "auto",
        max_length: int = 256,
    ) -> None:
        super().__init__()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = str(device)
        self.max_length = max_length
        self.llm_dim = 4096
        self.tokenizer = tokenizer
        self.backbone = backbone
        self.projector = projector

        self.to(self._device)
        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_dir: Union[str, Path],
        device: str = "auto",
        dtype: str = "bfloat16",
        merge_lora: bool = True,
    ) -> "QwenKimodoEncoder":
        """Load from a local directory or Hugging Face repo containing adapter.safetensors + config.json."""
        torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        path = Path(repo_id_or_dir)
        if path.is_dir():
            cfg_path = path / "config.json"
            weights_path = path / "adapter.safetensors"
        else:
            cfg_path = Path(hf_hub_download(repo_id=str(repo_id_or_dir), filename="config.json"))
            weights_path = Path(hf_hub_download(repo_id=str(repo_id_or_dir), filename="adapter.safetensors"))

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        base_id = cfg["base_model_name_or_path"]
        sd = load_file(str(weights_path))

        lora_sd = {k[len("lora.") :]: v for k, v in sd.items() if k.startswith("lora.")}
        proj_sd = {k[len("projector.") :]: v.float() for k, v in sd.items() if k.startswith("projector.")}

        tokenizer = AutoTokenizer.from_pretrained(base_id, padding_side="left")
        backbone = AutoModel.from_pretrained(base_id, dtype=torch_dtype)
        lora_cfg = LoraConfig(**cfg["lora"])
        backbone = get_peft_model(backbone, lora_cfg)
        set_peft_model_state_dict(backbone, lora_sd)
        if merge_lora:
            backbone = backbone.merge_and_unload()

        projector = KimodoProjector(**cfg["projector"])
        projector.load_state_dict(proj_sd)
        return cls(
            backbone=backbone,
            tokenizer=tokenizer,
            projector=projector,
            device=device,
            max_length=cfg.get("max_length", 256),
        )

    def to(self, device: Union[str, torch.device]):
        super().to(device)
        self._device = str(device)
        return self

    def eval(self):
        super().eval()
        self.backbone.eval()
        self.projector.eval()
        return self

    def get_device(self):
        return next(self.backbone.parameters()).device

    @torch.no_grad()
    def encode_raw(self, texts: list[str]) -> torch.Tensor:
        device = self.get_device()
        empty_mask = [len(t.strip()) == 0 for t in texts]
        out = torch.zeros((len(texts), self.llm_dim), dtype=torch.float32, device=device)

        non_empty_idx = [i for i, is_empty in enumerate(empty_mask) if not is_empty]
        if not non_empty_idx:
            return out

        non_empty_texts = [texts[i] for i in non_empty_idx]
        enc = self.tokenizer(
            non_empty_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(device)
        hidden = self.backbone(**enc).last_hidden_state
        pooled = last_token_pool(hidden, enc["attention_mask"])
        pooled = F.normalize(pooled.float(), p=2, dim=-1)
        out[non_empty_idx] = self.projector(pooled)
        return out

    def __call__(self, text: Union[list[str], str]):
        is_string = False
        if isinstance(text, str):
            text = [text]
            is_string = True

        encoded_text = self.encode_raw(text)[:, None, :]  # [B, 1, 4096]
        lengths = np.ones(len(encoded_text), dtype=int).tolist()

        if is_string:
            return encoded_text[0], lengths[0]
        return encoded_text, lengths
