"""Drop-in Qwen3-Embedding-0.6B text encoder for NVIDIA Kimodo (single-file adapter loader + quantization helpers)."""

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


class _AutocastDenoiser(nn.Module):
    """Runs Kimodo's denoiser in bf16/fp16 autocast while returning fp32 for skeleton/diffusion math."""

    def __init__(self, inner: nn.Module, amp_dtype: torch.dtype):
        super().__init__()
        self.inner = inner
        self.amp_dtype = amp_dtype

    def forward(self, *args, **kwargs):
        with torch.autocast("cuda", dtype=self.amp_dtype):
            out = self.inner(*args, **kwargs)
        return out.float() if isinstance(out, torch.Tensor) else out

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)


def _make_bnb_linear(weight: torch.Tensor, bias: Optional[torch.Tensor], mode: str) -> nn.Module:
    try:
        import bitsandbytes as bnb
    except ImportError as exc:
        raise ImportError(f"mode='{mode}' requires bitsandbytes: pip install bitsandbytes") from exc

    out_f, in_f = weight.shape
    if mode == "q8":
        layer = bnb.nn.Linear8bitLt(in_f, out_f, bias=bias is not None, has_fp16_weights=False)
        layer.weight = bnb.nn.Int8Params(
            weight.detach().to("cpu", torch.float16), requires_grad=False, has_fp16_weights=False
        )
        if bias is not None:
            layer.bias = nn.Parameter(bias.detach().to("cpu", torch.float16), requires_grad=False)
        return layer
    if mode == "q4":
        layer = bnb.nn.Linear4bit(
            in_f,
            out_f,
            bias=bias is not None,
            compute_dtype=torch.bfloat16,
            compress_statistics=True,
            quant_type="nf4",
        )
        layer.weight = bnb.nn.Params4bit(
            weight.detach().to("cpu", torch.bfloat16),
            requires_grad=False,
            compress_statistics=True,
            quant_type="nf4",
        )
        if bias is not None:
            layer.bias = nn.Parameter(bias.detach().to("cpu", torch.bfloat16), requires_grad=False)
        return layer
    raise ValueError(f"Unsupported quantization mode: {mode!r}")


class _QuantizedMHA(nn.Module):
    """Drop-in replacement for nn.MultiheadAttention (self-attention) with bnb q4/q8 projections."""

    def __init__(self, mha: nn.MultiheadAttention, mode: str):
        super().__init__()
        self.embed_dim = mha.embed_dim
        self.num_heads = mha.num_heads
        self.head_dim = mha.embed_dim // mha.num_heads
        self.batch_first = mha.batch_first
        self._qkv_same_embed_dim = False
        self.in_proj_bias = None
        self.in_proj_weight = None
        self.in_proj = _make_bnb_linear(mha.in_proj_weight, mha.in_proj_bias, mode)
        self.out_proj = _make_bnb_linear(mha.out_proj.weight, mha.out_proj.bias, mode)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask=None,
        need_weights: bool = False,
        attn_mask=None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ):
        x = query if self.batch_first else query.transpose(0, 1)
        bsz, seq_len, dim = x.shape
        q, k, v = self.in_proj(x).chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        sdpa_mask = None
        if key_padding_mask is not None:
            sdpa_mask = (~key_padding_mask)[:, None, None, :] if key_padding_mask.dtype == torch.bool else key_padding_mask[:, None, None, :].to(q.dtype)
        if attn_mask is not None:
            am = ~attn_mask if attn_mask.dtype == torch.bool else attn_mask
            sdpa_mask = am if sdpa_mask is None else (sdpa_mask & am if sdpa_mask.dtype == torch.bool else sdpa_mask + am)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, is_causal=is_causal)
        out = self.out_proj(attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim))
        return (out if self.batch_first else out.transpose(0, 1)), None


def quantize_kimodo(model, mode: str = "bf16", device: str = "cuda"):
    """Convert Kimodo's denoiser to 'bf16' / 'fp16' (no bnb) or 'q4' / 'q8' (requires bitsandbytes).

    Recommended:
      - 'bf16' (0.60 GB, 2.5x faster than fp32, no extra dependencies)
      - 'q4'   (0.21 GB, NF4 weight-only quantization, requires bitsandbytes)
    """
    if mode not in ("bf16", "fp16", "q4", "q8"):
        raise ValueError(f"mode must be one of 'bf16', 'fp16', 'q4', 'q8'; got {mode!r}")

    if mode in ("bf16", "fp16"):
        dt = torch.bfloat16 if mode == "bf16" else torch.float16
        model.denoiser = _AutocastDenoiser(model.denoiser.to(device=device, dtype=dt), dt)
        return model

    compute_dt = torch.float16 if mode == "q8" else torch.bfloat16
    denoiser = model.denoiser.to(device="cpu")

    def _replace(module: nn.Module):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.MultiheadAttention):
                setattr(module, name, _QuantizedMHA(child, mode))
            elif (
                isinstance(child, nn.Linear)
                and child.in_features >= 64
                and child.out_features >= 64
                and (child.in_features % 16 == 0)
                and (child.out_features % 16 == 0)
            ):
                setattr(module, name, _make_bnb_linear(child.weight, child.bias, mode))
            else:
                _replace(child)

    _replace(denoiser)
    model.denoiser = _AutocastDenoiser(denoiser.to(device), compute_dt)
    return model


class QwenKimodoEncoder(nn.Module):
    """Drop-in replacement for kimodo.model.LLM2VecEncoder (~0.65–1.25 GB VRAM vs ~16 GB)."""

    def __init__(
        self,
        backbone: nn.Module,
        tokenizer,
        projector: KimodoProjector,
        device: str = "auto",
        max_length: int = 256,
        _skip_backbone_to: bool = False,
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

        if _skip_backbone_to:
            self.projector.to(self._device)
        else:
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
        quant: Optional[str] = None,
        merge_lora: bool = True,
    ) -> "QwenKimodoEncoder":
        """Load from a local directory or Hugging Face repo containing adapter.safetensors + config.json.

        Args:
            quant: Optional quantization mode: None / 'bf16' / 'fp16' (pure PyTorch) or 'q4' / 'q8' (requires bitsandbytes).
        """
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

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
        lora_cfg = LoraConfig(**cfg["lora"])

        if quant in ("q4", "q8"):
            try:
                from transformers import BitsAndBytesConfig
                import bitsandbytes  # noqa: F401
            except ImportError as exc:
                raise ImportError(f"quant='{quant}' requires bitsandbytes: pip install bitsandbytes") from exc

            if quant == "q4":
                qcfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            else:
                qcfg = BitsAndBytesConfig(load_in_8bit=True)

            dev_idx = 0 if str(device) == "cuda" else device
            backbone = AutoModel.from_pretrained(base_id, quantization_config=qcfg, device_map={"": dev_idx})
            backbone = get_peft_model(backbone, lora_cfg)
            set_peft_model_state_dict(backbone, lora_sd)
            lora_dt = torch.bfloat16 if quant == "q4" else torch.float16
            for name, p in backbone.named_parameters():
                if "lora_" in name:
                    p.data = p.data.to(device=device, dtype=lora_dt)

            projector = KimodoProjector(**cfg["projector"])
            projector.load_state_dict(proj_sd)
            return cls(
                backbone=backbone,
                tokenizer=tokenizer,
                projector=projector,
                device=device,
                max_length=cfg.get("max_length", 256),
                _skip_backbone_to=True,
            )

        if quant == "bf16":
            torch_dtype = torch.bfloat16
        elif quant == "fp16":
            torch_dtype = torch.float16
        elif quant is None:
            torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        else:
            raise ValueError(f"quant must be None, 'bf16', 'fp16', 'q8', or 'q4'; got {quant!r}")

        backbone = AutoModel.from_pretrained(base_id, dtype=torch_dtype)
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
        return next(self.projector.parameters()).device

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
