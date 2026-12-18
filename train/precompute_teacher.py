"""Precompute exact zero-padding Llama-3-8B LLM2Vec teacher embeddings for train & val prompts."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time

import numpy as np
from peft import PeftModel
import torch
from transformers import AutoTokenizer


def load_teacher(kimodo_repo: Path, base_model: str, device: str):
    sys.path.insert(0, str(kimodo_repo))
    from kimodo.model.llm2vec.llm2vec import LLM2Vec
    from kimodo.model.llm2vec.models.bidirectional_llama import LlamaBiModel

    tok = AutoTokenizer.from_pretrained(base_model)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    m = LlamaBiModel.from_pretrained(base_model, dtype=torch.bfloat16)
    m.config._name_or_path = "meta-llama/Meta-Llama-3-8B-Instruct"
    m = PeftModel.from_pretrained(m, "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp").merge_and_unload()
    m = PeftModel.from_pretrained(m, "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised").merge_and_unload()
    model = LLM2Vec(
        model=m, tokenizer=tok, pooling_mode="mean", max_length=512, doc_max_length=400, skip_instruction=True
    ).to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


@torch.inference_mode()
def encode_exact_buckets(model, prompts: list[str], batch_size: int, device: str, out_path: Path) -> None:
    """Bucket prompts by exact token length so every batch has zero padding (matches bs=1 to >0.9999 cos)."""
    n = len(prompts)
    mm = np.lib.format.open_memmap(str(out_path), mode="w+", dtype=np.float16, shape=(n, 4096))

    formatted = [model.prepare_for_tokenization(model._convert_to_str("", p)) for p in prompts]
    buckets: dict[int, list[int]] = defaultdict(list)
    for i, ft in enumerate(formatted):
        length = len(model.tokenizer.encode(ft.replace("!@#$%^&*()", ""), add_special_tokens=True, truncation=True, max_length=model.max_length))
        buckets[length].append(i)

    batches = []
    for length in sorted(buckets.keys(), reverse=True):
        idxs = buckets[length]
        bs = 1 if batch_size == 1 else (24 if length > 140 else (32 if length > 96 else batch_size))
        for s in range(0, len(idxs), bs):
            batches.append(idxs[s : s + bs])

    t0, done = time.time(), 0
    for b_idx, idxs in enumerate(batches, 1):
        feats = model.tokenize([formatted[i] for i in idxs])
        feats = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in feats.items()}
        mm[idxs] = model.forward(feats).float().cpu().numpy().astype(np.float16)
        done += len(idxs)
        if b_idx % 100 == 0 or done == n:
            rate = done / max(time.time() - t0, 1e-6)
            print(f"[{out_path.name}] {done}/{n} ({100*done/n:.1f}%) | {rate:.1f} prompts/s", flush=True)
    mm.flush()
    del mm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--kimodo-repo", type=Path, required=True)
    parser.add_argument("--base-model", type=str, default="NousResearch/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_teacher(args.kimodo_repo, args.base_model, device)

    val_prompts = [l.strip() for l in (args.data_dir / "val_prompts.txt").read_text().splitlines() if l.strip()]
    train_prompts = [l.strip() for l in (args.data_dir / "train_prompts.txt").read_text().splitlines() if l.strip()]

    encode_exact_buckets(model, val_prompts, batch_size=1, device=device, out_path=args.data_dir / "teacher_val.fp16.npy")
    encode_exact_buckets(model, train_prompts, batch_size=args.batch_size, device=device, out_path=args.data_dir / "teacher_train.fp16.npy")


if __name__ == "__main__":
    main()
