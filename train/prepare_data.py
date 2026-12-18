"""Build the 288k train / 2.3k val prompt corpus and extract Kimodo's frozen embed_text weights."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import re
import zipfile

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import torch

ACTION_WORDS = {
    "walk", "walks", "walked", "walking", "run", "runs", "running", "jump", "jumps", "jumping",
    "dance", "dances", "dancing", "stand", "stands", "standing", "sit", "sits", "sitting",
    "move", "moves", "moving", "hand", "hands", "arm", "arms", "leg", "legs", "foot", "feet",
    "head", "body", "turn", "turns", "turning", "leap", "climb", "swim", "throw", "kick",
    "hold", "holds", "holding", "carry", "carries", "carrying", "reach", "bend", "kneel", "crouch",
    "wave", "point", "swing", "spin", "step", "steps", "stride", "balance", "posture", "gesture",
}


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\r", " ").replace("\n", " ")).strip()


def trim_to_word_range(text: str, min_w: int = 30, max_w: int = 120) -> str | None:
    text = clean_text(text)
    words = text.split()
    if len(words) < min_w:
        return None
    if len(words) <= max_w:
        return text
    sents = re.split(r"(?<=[.!?])\s+", text)
    acc, count = [], 0
    for s in sents:
        sw = len(s.split())
        if count + sw > max_w:
            break
        acc.append(s)
        count += sw
    return " ".join(acc) if count >= min_w else " ".join(words[:max_w])


def fetch_humanml3d() -> tuple[list[str], list[str]]:
    repo = "lavinal712/HumanML3D"
    files = {f: hf_hub_download(repo_id=repo, filename=f, repo_type="dataset") for f in ["texts.zip", "val.txt", "test.txt"]}
    val_ids = {l.strip() for f in ("val.txt", "test.txt") for l in Path(files[f]).read_text().splitlines() if l.strip()}
    train_p, val_p = [], []
    with zipfile.ZipFile(files["texts.zip"], "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".txt"):
                continue
            target = val_p if Path(name).stem in val_ids else train_p
            for line in zf.read(name).decode("utf-8", errors="ignore").splitlines():
                cap = clean_text(line.split("#", 1)[0])
                if len(cap) >= 4:
                    target.append(cap)
    return train_p, val_p


def fetch_motionx() -> list[str]:
    repo = "YuhongZhang/Motion-Xplusplus"
    zips = [f"text/semantic_label/{k}.zip" for k in ["animation", "haa500", "humman", "idea400", "kungfu", "music", "perform"]]
    out = []
    with ThreadPoolExecutor(max_workers=len(zips)) as ex:
        for fut in as_completed([ex.submit(hf_hub_download, repo_id=repo, filename=z, repo_type="dataset") for z in zips]):
            with zipfile.ZipFile(fut.result(), "r") as zf:
                for name in zf.namelist():
                    if name.endswith(".txt"):
                        for line in zf.read(name).decode("utf-8", errors="ignore").splitlines():
                            cap = clean_text(line)
                            if len(cap) >= 4:
                                out.append(cap)
    return out


def fetch_coco(max_samples: int = 100_000) -> list[str]:
    ds = load_dataset("sentence-transformers/coco-captions", "pair", split="train")
    out = [clean_text(row[c]) for row in ds for c in ("caption1", "caption2") if isinstance(row.get(c), str) and len(row[c].strip()) >= 6]
    out = list(dict.fromkeys(out))
    random.Random(42).shuffle(out)
    return out[:max_samples]


def fetch_nli(max_samples: int = 40_000) -> list[str]:
    ds = load_dataset("sentence-transformers/all-nli", "pair", split="train")
    out = []
    for row in ds:
        for c in ("anchor", "positive"):
            v = row.get(c)
            if isinstance(v, str) and 6 <= len(v.strip()) <= 220:
                out.append(clean_text(v))
        if len(out) >= max_samples * 3:
            break
    out = list(dict.fromkeys(out))
    random.Random(43).shuffle(out)
    return out[:max_samples]


def fetch_sharegpt4v(max_samples: int = 40_000) -> list[str]:
    path = hf_hub_download(
        repo_id="Lin-Chen/ShareGPT4V",
        filename="sharegpt4v_instruct_gpt4-vision_cap100k.json",
        repo_type="dataset",
    )
    out = []
    for item in json.loads(Path(path).read_text(encoding="utf-8")):
        for turn in item.get("conversations") or []:
            if turn.get("from") in ("gpt", "assistant"):
                val = trim_to_word_range(turn.get("value", ""), 30, 120)
                if val:
                    out.append(val)
                    break
    out = list(dict.fromkeys(out))
    random.Random(101).shuffle(out)
    return out[:max_samples]


def fetch_wikipedia(target_action: int = 20_000, target_general: int = 20_000) -> list[str]:
    ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    rng = random.Random(202)
    action, general, seen = [], [], set()
    for row in ds:
        if len(action) >= target_action and len(general) >= target_general:
            break
        doc = row.get("text", "")
        if len(doc) < 250:
            continue
        for p in [x.strip() for x in doc.split("\n\n") if len(x.strip()) >= 160][:4]:
            if p.startswith(("==", "*", "|", "{", "Category:", "See also", "References")):
                continue
            chunk = trim_to_word_range(p, 30, 120)
            if not chunk or chunk in seen:
                continue
            hits = len(set(re.findall(r"[a-z]+", chunk.lower())) & ACTION_WORDS)
            if hits >= 2 and len(action) < target_action:
                action.append(chunk)
                seen.add(chunk)
            elif len(general) < target_general and rng.random() < 0.25:
                general.append(chunk)
                seen.add(chunk)
    out = action + general
    rng.shuffle(out)
    return out


def extract_kimodo_embed_text(out_path: Path) -> None:
    ckpt = hf_hub_download(repo_id="nvidia/Kimodo-SOMA-RP-v1.2", filename="model.safetensors")
    sd = load_file(ckpt)
    extracted = {k.replace("denoiser.backbone.", ""): v.float().cpu() for k, v in sd.items() if "embed_text" in k}
    torch.save(extracted, out_path)
    print(f"Saved frozen Kimodo embed_text weights -> {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    extract_kimodo_embed_text(args.out_dir / "kimodo_embed_text.pt")

    hml_train, hml_val = fetch_humanml3d()
    mx = fetch_motionx()
    coco = fetch_coco(100_000)
    nli = fetch_nli(40_000)
    sg4v = fetch_sharegpt4v(40_000)
    wiki = fetch_wikipedia(20_000, 20_000)

    rng = random.Random(123)
    hml_val_u = list(dict.fromkeys(hml_val))
    rng.shuffle(hml_val_u)
    val_motion = hml_val_u[:2000]
    val_ood = nli[:300]
    val_all = list(dict.fromkeys(val_motion + val_ood))
    val_set = set(val_all)

    train_all = [p for p in dict.fromkeys(hml_train + mx + coco + nli[300:] + sg4v + wiki) if p not in val_set]
    rng.shuffle(train_all)

    (args.out_dir / "train_prompts.txt").write_text("\n".join(train_all) + "\n", encoding="utf-8")
    (args.out_dir / "val_prompts.txt").write_text("\n".join(val_all) + "\n", encoding="utf-8")
    summary = {"train_count": len(train_all), "val_count": len(val_all), "val_ood_count": len(val_ood)}
    (args.out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Dataset ready:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
