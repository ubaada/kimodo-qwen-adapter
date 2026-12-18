"""Train Qwen3-Embedding-0.6B + LoRA + MLP projector and export a single bf16 adapter.safetensors."""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from safetensors.torch import save_file
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kimodo_qwen_encoder import KimodoProjector, last_token_pool

BASE_MODEL = "Qwen/Qwen3-Embedding-0.6B"


class PromptTeacherDataset(Dataset):
    def __init__(self, prompts: list[str], embs: np.ndarray):
        self.prompts = prompts
        self.embs = embs

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int):
        return self.prompts[idx], self.embs[idx]


def load_kimodo_projs(path: Path, device: str) -> tuple[nn.Linear, nn.Linear]:
    sd = torch.load(path, map_location=device, weights_only=True)
    root_p, body_p = nn.Linear(4096, 1024, device=device), nn.Linear(4096, 1024, device=device)
    root_p.weight.data.copy_(sd["root_model.embed_text.weight"])
    root_p.bias.data.copy_(sd["root_model.embed_text.bias"])
    body_p.weight.data.copy_(sd["body_model.embed_text.weight"])
    body_p.bias.data.copy_(sd["body_model.embed_text.bias"])
    for m in (root_p, body_p):
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
    return root_p, body_p


@torch.inference_mode()
def evaluate(backbone, projector, tokenizer, val_prompts, y_val, root_p, body_p, device: str) -> dict[str, float]:
    backbone.eval()
    projector.eval()
    preds = []
    for s in range(0, len(val_prompts), 128):
        enc = tokenizer(val_prompts[s : s + 128], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        out = backbone(**enc).last_hidden_state
        pooled = F.normalize(last_token_pool(out, enc["attention_mask"]).float(), p=2, dim=-1)
        preds.append(projector(pooled))
    pred = torch.cat(preds, dim=0)
    return {
        "full4096_cos": F.cosine_similarity(pred, y_val, dim=-1).mean().item(),
        "root1024_cos": F.cosine_similarity(root_p(pred), root_p(y_val), dim=-1).mean().item(),
        "body1024_cos": F.cosine_similarity(body_p(pred), body_p(y_val), dim=-1).mean().item(),
    }


def warmup_projector(backbone, tokenizer, train_prompts, y_train, root_p, body_p, device: str, epochs: int = 20) -> KimodoProjector:
    """Fast Stage-1 MLP warmup on frozen Qwen3-Embedding-0.6B embeddings."""
    print("Precomputing frozen Qwen embeddings for MLP warmup...", flush=True)
    backbone.eval()
    xs = []
    with torch.inference_mode():
        for s in range(0, len(train_prompts), 128):
            enc = tokenizer(train_prompts[s : s + 128], padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
            out = backbone(**enc).last_hidden_state
            xs.append(F.normalize(last_token_pool(out, enc["attention_mask"]).float(), p=2, dim=-1).cpu())
    x_all = torch.cat(xs, dim=0)
    y_all = torch.from_numpy(np.array(y_train, dtype=np.float32))

    proj = KimodoProjector(1024, 2048, 4096, 0.05).to(device)
    loader = DataLoader(TensorDataset(x_all, y_all), batch_size=512, shuffle=True, drop_last=True)
    opt = torch.optim.AdamW(proj.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loader))

    for ep in range(1, epochs + 1):
        proj.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            pred = proj(bx)
            loss = (
                2.0 * (F.mse_loss(root_p(pred), root_p(by)) + F.mse_loss(body_p(pred), body_p(by)))
                + F.mse_loss(pred, by)
                + (1.0 - F.cosine_similarity(pred, by, dim=-1)).mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            opt.step()
            sched.step()
        if ep in (1, epochs):
            print(f"  [MLP warmup] epoch {ep}/{epochs} loss={loss.item():.4f}", flush=True)
    return proj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("publish/hf"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_prompts = [l.strip() for l in (args.data_dir / "train_prompts.txt").read_text().splitlines() if l.strip()]
    val_prompts = [l.strip() for l in (args.data_dir / "val_prompts.txt").read_text().splitlines() if l.strip()]
    y_train = np.load(args.data_dir / "teacher_train.fp16.npy", mmap_mode="r")
    y_val = torch.from_numpy(np.load(args.data_dir / "teacher_val.fp16.npy").astype(np.float32)).to(device)
    root_p, body_p = load_kimodo_projs(args.data_dir / "kimodo_embed_text.pt", device)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, padding_side="left")
    base = AutoModel.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).to(device)
    projector = warmup_projector(base, tokenizer, train_prompts, y_train, root_p, body_p, device)

    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    backbone = get_peft_model(base, lora_cfg).to(device)
    backbone.print_trainable_parameters()

    def collate_fn(batch):
        ts, embs = zip(*batch)
        enc = tokenizer(list(ts), padding=True, truncation=True, max_length=192, return_tensors="pt")
        return enc, torch.from_numpy(np.stack(embs).astype(np.float32))

    loader = DataLoader(PromptTeacherDataset(train_prompts, y_train), batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True, collate_fn=collate_fn)
    opt = torch.optim.AdamW([
        {"params": [p for p in backbone.parameters() if p.requires_grad], "lr": 1e-4, "weight_decay": 1e-2},
        {"params": projector.parameters(), "lr": 2e-4, "weight_decay": 1e-4},
    ])
    total_steps = args.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / 150 if s < 150 else 0.5 * (1.0 + math.cos(math.pi * (s - 150) / max(1, total_steps - 150)))
    )

    best_score, best_state = -1.0, None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        backbone.train()
        projector.train()
        for step, (enc, by) in enumerate(loader, 1):
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            by = by.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(**enc).last_hidden_state
            pooled = F.normalize(last_token_pool(out, enc["attention_mask"]).float(), p=2, dim=-1)
            pred = projector(pooled)

            p_n, t_n = F.normalize(pred, dim=-1), F.normalize(by, dim=-1)
            loss = (
                2.0 * (F.mse_loss(root_p(pred), root_p(by)) + F.mse_loss(body_p(pred), body_p(by)))
                + F.mse_loss(pred, by)
                + (1.0 - F.cosine_similarity(pred, by, dim=-1)).mean()
                + 0.5 * F.mse_loss(p_n @ p_n.T, t_n @ t_n.T)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(projector.parameters()) + [p for p in backbone.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            if step % 1000 == 0 or step == len(loader):
                print(f"Epoch {ep}/{args.epochs} step {step}/{len(loader)} | loss={loss.item():.4f} | {time.time()-t0:.0f}s", flush=True)

        m = evaluate(backbone, projector, tokenizer, val_prompts, y_val, root_p, body_p, device)
        print(f"[VAL E{ep}] {json.dumps({k: round(v, 4) for k, v in m.items()})}", flush=True)
        score = 0.5 * (m["root1024_cos"] + m["body1024_cos"])
        if score > best_score:
            best_score = score
            best_state = {
                **{f"lora.{k}": v.detach().cpu().to(torch.bfloat16).contiguous() for k, v in get_peft_model_state_dict(backbone).items()},
                **{f"projector.{k}": v.detach().cpu().to(torch.bfloat16).contiguous() for k, v in projector.state_dict().items()},
            }

    save_file(best_state, str(args.out_dir / "adapter.safetensors"))
    cfg = {
        "architecture": "QwenKimodoEncoder",
        "base_model_name_or_path": BASE_MODEL,
        "target_motion_model": "nvidia/Kimodo-SOMA-RP-v1.2",
        "llm_dim": 4096,
        "max_length": 256,
        "pooling": "last_token_l2norm",
        "lora": {"r": 32, "lora_alpha": 64, "lora_dropout": 0.05, "target_modules": lora_cfg.target_modules, "bias": "none"},
        "projector": {"in_dim": 1024, "hidden_dim": 2048, "out_dim": 4096, "dropout": 0.05},
    }
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Exported single-file bf16 adapter -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
