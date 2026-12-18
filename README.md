# Kimodo Qwen3-0.6B Text Encoder

Drop-in replacement for NVIDIA Kimodo's heavy 8B Llama-3 text encoder, powered by **Qwen3-Embedding-0.6B**.

![Architecture](./assets/architecture.svg)

- **~7× less VRAM:** cuts total GPU memory from **~17.2 GB to 2.43 GB**
- **Small download:** single **67 MB** adapter file + 1.2 GB Qwen base (~1.27 GB total vs ~16.1 GB)
- **No motion retraining:** works directly with frozen [`nvidia/Kimodo-SOMA-RP-v1.2`](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2)
- **Matches Llama-3-8B:** ties on `R@1` and `R@5` text-to-motion retrieval
- **Weights on Hugging Face:** [`ubaada/kimodo-qwen3-0.6b-adapter`](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter)
- **Live 3D Demo (4×4 Precision Grid):** [`ubaada/kimodo-qwen-demo`](https://huggingface.co/spaces/ubaada/kimodo-qwen-demo)

## Benchmark (`Kimodo-SOMA-RP-v1.2`, 64 held-out prompts)

| Metric | Llama-3-8B (Official) | **Qwen3-0.6B Adapter (Ours)** |
| :--- | :---: | :---: |
| **Total VRAM (Encoder + Kimodo)** | ~17.2 GB | **2.43 GB** *(~7× smaller)* |
| **Download Size (Encoder)** | ~16.1 GB | **~1.27 GB** *(67 MB adapter + 1.2 GB Qwen base)* |
| **TMR Text-Motion Similarity** | 0.8329 | **0.8226** *(98.8%)* |
| **TMR R@1 / R@5 / R@10** | 67.2% / 93.8% / 96.9% | **67.2% / 93.8% / 95.3%** |
| **Median Retrieval Rank** | 1.0 | **1.0** |
| **Motion Similarity vs. Llama** | 1.0000 | **0.9046** *(MPJPE `0.232 m`)* |

## Quantization Grid (32 Complex Multi-Phase Prompts, 5 s)

Baseline **Llama-3-8B + Kimodo fp32**: `17.20 GB` VRAM · `0.7993` TMR Sim · `75.0%` R@1.  
👉 **[Compare all 16 precision combos live in 3D on Hugging Face Spaces →](https://huggingface.co/spaces/ubaada/kimodo-qwen-demo)**

| Qwen \ Kimodo | Kimodo `bf16`<br>`0.60 GB · 15.3s` | Kimodo `fp16`<br>`0.60 GB · 15.5s` | Kimodo `q8` (INT8)<br>`0.37 GB · 18.2s` | Kimodo `q4` (NF4)<br>`0.21 GB · 17.2s` |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen `bf16`**<br>`1.26 GB` | **0.7899** ⭐ *Fast + Top R@1*<br>R@1 78.1% · 1.86 GB | 0.7885<br>R@1 81.2% · 1.86 GB | 0.7306<br>R@1 46.9% · 1.63 GB | 0.7694<br>R@1 68.8% · 1.47 GB |
| **Qwen `fp16`**<br>`1.26 GB` | 0.7904<br>R@1 75.0% · 1.86 GB | 0.7881<br>R@1 75.0% · 1.86 GB | 0.7290<br>R@1 43.8% · 1.63 GB | 0.7704<br>R@1 71.9% · 1.47 GB |
| **Qwen `q8`**<br>`0.89 GB` | **0.7904** ⭐ *Best Sweet Spot*<br>R@1 75.0% · 1.49 GB | 0.7885<br>R@1 75.0% · 1.49 GB | 0.7293<br>R@1 46.9% · 1.26 GB | **0.7684** ⭐ *1.1 GB Balanced*<br>R@1 68.8% · 1.10 GB |
| **Qwen `q4`**<br>`0.65 GB` | 0.7583<br>R@1 65.6% · 1.25 GB | 0.7587<br>R@1 68.8% · 1.25 GB | 0.7057<br>R@1 50.0% · 1.02 GB | **0.7501** ⭐ *0.85 GB Min VRAM*<br>R@1 65.6% · 0.85 GB |

> **Notes:** Running Kimodo in `bf16` is **2.5× faster** and half the VRAM of `fp32`. Avoid `bitsandbytes` `q8` (`LLM.int8()`) on Kimodo — per-step activation quantization compounds across 50 diffusion steps, whereas weight-only `q4` (NF4 + `bf16` compute) holds up cleanly down to **0.85 GB total VRAM** (~20× smaller than baseline).

## Quickstart

```bash
pip install -r requirements.txt
```

```python
from kimodo.model.load_model import load_model
from kimodo_qwen_encoder import QwenKimodoEncoder

text_encoder = QwenKimodoEncoder.from_pretrained("ubaada/kimodo-qwen3-0.6b-adapter", device="cuda")
model = load_model("Kimodo-SOMA-RP-v1.2", device="cuda", text_encoder=text_encoder)

motion = model(
    prompts=["A person runs forward and then leaps over an obstacle in front of them."],
    num_frames=120,
)
```

## Reproducing Training

```bash
# 1. Build 288k prompt corpus & extract Kimodo's frozen embed_text projections
python train/prepare_data.py --out-dir data

# 2. Precompute exact zero-padding Llama-3-8B LLM2Vec teacher embeddings
python train/precompute_teacher.py --data-dir data --kimodo-repo /path/to/kimodo

# 3. Train (MLP warmup -> LoRA r=32 + MLP co-training) & export single-file bf16 adapter
python train/train.py --data-dir data --out-dir publish/hf

# 4. Run 64-prompt Kimodo + TMR benchmark
python train/evaluate.py --adapter-dir publish/hf --data-dir data --kimodo-repo /path/to/kimodo
```

## Interactive 3D Side-by-Side Viewer

Open [`docs/index.html`](./docs/index.html) (or enable GitHub Pages on `docs/`) to compare Llama-3-8B vs. Qwen3-0.6B side-by-side on Kimodo's rigged SOMA mesh.

## License

Apache-2.0
