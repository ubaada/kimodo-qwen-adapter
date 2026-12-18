"""Evaluate QwenKimodoEncoder vs Llama-3-8B teacher end-to-end on frozen Kimodo-SOMA-RP-v1.2 + TMR."""

import argparse
import json
from pathlib import Path
import sys

from huggingface_hub import snapshot_download
import numpy as np
from omegaconf import OmegaConf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kimodo_qwen_encoder import QwenKimodoEncoder


class PrecomputedEnc(torch.nn.Module):
    def __init__(self, m: dict[str, torch.Tensor], device: str = "cuda"):
        super().__init__()
        self.m, self._device = m, device

    def to(self, d):
        self._device = str(d)
        return self

    def eval(self):
        return self

    def __call__(self, text):
        ts = [text] if isinstance(text, str) else list(text)
        out = torch.stack([torch.zeros((1, 4096)) if not t.strip() else self.m[t.strip()].unsqueeze(0) for t in ts]).to(self._device)
        return (out[0], 1) if isinstance(text, str) else (out, [1] * len(ts))


def generate_motions(model, prompts: list[str], num_frames: int = 120, num_steps: int = 50, batch_size: int = 16):
    all_j = []
    for s in range(0, len(prompts), batch_size):
        torch.manual_seed(42 + s)
        torch.cuda.manual_seed_all(42 + s)
        out = model(prompts=prompts[s : s + batch_size], num_frames=num_frames, num_denoising_steps=num_steps, post_processing=False, return_numpy=False, progress_bar=lambda x: x)
        all_j.append(out["posed_joints"].cpu())
    return torch.cat(all_j, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", type=str, default="ubaada/kimodo-qwen3-0.6b-adapter")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--kimodo-repo", type=Path, required=True)
    parser.add_argument("--num-prompts", type=int, default=64)
    args = parser.parse_args()

    sys.path.insert(0, str(args.kimodo_repo))
    from kimodo.metrics.retrieval import contrastive_metrics, get_score_matrix_unit, get_scores_unit
    from kimodo.model.load_model import load_model
    from kimodo.model.loading import instantiate_from_dict
    from kimodo.sanitize import sanitize_texts

    device = "cuda" if torch.cuda.is_available() else "cpu"
    val_prompts = [l.strip() for l in (args.data_dir / "val_prompts.txt").read_text().splitlines() if l.strip()][: args.num_prompts]
    teacher_val = np.load(args.data_dir / "teacher_val.fp16.npy").astype(np.float32)

    p2t = {}
    for i, p in enumerate(val_prompts):
        emb = torch.from_numpy(teacher_val[i])
        p2t[p] = emb
        p2t[sanitize_texts([p])[0]] = emb

    enc = QwenKimodoEncoder.from_pretrained(args.adapter_dir, device=device)
    kimodo = load_model("Kimodo-SOMA-RP-v1.2", device=device, text_encoder=enc)
    vram_gb = torch.cuda.memory_allocated() / 1e9 if device == "cuda" else 0.0

    qwen_j = generate_motions(kimodo, val_prompts)
    teacher_enc = PrecomputedEnc(p2t, device=device)
    kimodo.text_encoder = teacher_enc
    llama_j = generate_motions(kimodo, val_prompts)
    mpjpe = torch.norm(qwen_j - llama_j, dim=-1).mean().item()

    del kimodo
    torch.cuda.empty_cache()

    tmr_dir = Path(snapshot_download("nvidia/TMR-SOMA-RP-v1"))
    tmr_cfg = OmegaConf.to_container(OmegaConf.merge(OmegaConf.load(tmr_dir / "config.yaml"), OmegaConf.create({"checkpoint_dir": str(tmr_dir)})), resolve=True)
    tmr_cfg.pop("checkpoint_dir", None)
    tmr_cfg["text_encoder"] = None
    tmr = instantiate_from_dict(tmr_cfg, overrides={"device": device}).eval()
    tmr.raw_text_encoder = teacher_enc
    lengths = torch.full((len(val_prompts),), 120, dtype=torch.long, device=device)

    with torch.inference_mode():
        t_lat = tmr.encode_raw_text(val_prompts, unit_vector=True).cpu().numpy()
        l_lat = tmr.encode_motion(llama_j.to(device), lengths=lengths, original_skeleton=tmr.skeleton.somaskel77, unit_vector=True).cpu().numpy()
        q_lat = tmr.encode_motion(qwen_j.to(device), lengths=lengths, original_skeleton=tmr.skeleton.somaskel77, unit_vector=True).cpu().numpy()

    res = {
        "vram_qwen_plus_kimodo_gb": round(vram_gb, 3),
        "llama_tmr_t2m_sim": round(float(np.mean(get_scores_unit(l_lat, t_lat))), 4),
        "qwen_tmr_t2m_sim": round(float(np.mean(get_scores_unit(q_lat, t_lat))), 4),
        "motion_to_motion_sim": round(float(np.mean(get_scores_unit(q_lat, l_lat))), 4),
        "same_seed_mpjpe_m": round(mpjpe, 4),
        "llama_retrieval": {k: round(float(v), 2) for k, v in contrastive_metrics(get_score_matrix_unit(t_lat, l_lat)).items()},
        "qwen_retrieval": {k: round(float(v), 2) for k, v in contrastive_metrics(get_score_matrix_unit(t_lat, q_lat)).items()},
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
