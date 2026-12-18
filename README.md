https://github.com/user-attachments/assets/97990067-6da7-481e-897e-fa8086cb6150

# Kimodo Qwen3-0.6B Text Encoder

Drop-in replacement for NVIDIA Kimodo's heavy 8B Llama-3 text encoder, powered by **Qwen3-Embedding-0.6B**.

![Architecture](./assets/architecture.svg)

- **~7× less VRAM:** cuts total GPU memory from **~17.2 GB to 2.43 GB**
- **Small download:** single **67 MB** adapter file + 1.2 GB Qwen base (~1.27 GB total vs ~16.1 GB)
- **No motion retraining:** works directly with frozen [`nvidia/Kimodo-SOMA-RP-v1.2`](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2)
- **Matches Llama-3-8B:** ties on `R@1` and `R@5` text-to-motion retrieval
- **Weights on Hugging Face:** [`ubaada/kimodo-qwen3-0.6b-adapter`](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter)
- **Animate your own 3D character:** describe a move and the script adapts the animation to your character’s skeleton (retargeting), producing an animated `.glb` - see “Just tell me how to use it”
- **Live 3D Demo (4×4 Precision Grid):** [`ubaada/kimodo-qwen-demo`](https://huggingface.co/spaces/ubaada/kimodo-qwen-demo)

<details>
<summary><strong>Just tell me how to use it</strong></summary>

### Setup

```bash
git clone https://github.com/ubaada/kimodo-qwen-adapter && cd kimodo-qwen-adapter
pip install -r requirements.txt pygltflib bitsandbytes git+https://github.com/nv-tlabs/kimodo.git
```

### Option 1 - Easy: animate your own 3D character

Got a 3D character file (`.glb`) with a skeleton? Describe a move in plain English and get back the same character doing it - ready to drop into a game engine, Blender, or a web page.

```bash
python kimodo_glb.py animate --glb my_character.glb \
  --prompt "A person waves hello." --out waving.glb --quant q4
```

Works with most humanoid characters, including ones made in common tools or auto-rigged by AI.

<details>
<summary><strong>Using this with an AI agent to build a 3D world</strong></summary>

Point your agent to [this repository](https://github.com/ubaada/kimodo-qwen-adapter). You'll need a 3D character model that is **rigged** - meaning it has a skeleton that can move the character. Your agent may be able to rig the model for you; otherwise, try a tool like SkinTokens or another auto-rigging tool. Agents may find rigging easier to handle than creating animations from scratch, though results will vary.

</details>

### Option 2 - Python: get the raw motion data

For building your own pipeline. You get joint positions and rotations, with no 3D character attached.

```python
from kimodo.model.load_model import load_model
from kimodo_qwen_encoder import QwenKimodoEncoder, quantize_kimodo

text_encoder = QwenKimodoEncoder.from_pretrained("ubaada/kimodo-qwen3-0.6b-adapter", device="cuda")
model = load_model("Kimodo-SOMA-RP-v1.2", device="cuda", text_encoder=text_encoder)
model = quantize_kimodo(model, "bf16")

motion = model(prompts=["A person runs forward and then jumps."], num_frames=120)
```

> **Low on GPU memory?** `--quant q4` (or `quant="q4"` + `quantize_kimodo(model, "q4")`) runs in under 1 GB of VRAM with almost no quality loss.

</details>



<details>
<summary><strong>Benchmark</strong></summary>

Evaluated on frozen `nvidia/Kimodo-SOMA-RP-v1.2` across 64 held-out prompts (18 official Kimodo demo prompts + 46 held-out HumanML3D descriptions) at **default precision** (`bf16` encoder + `fp32` Kimodo). See **Quantization Benchmarks** below for `fp16` / `q8` / `q4` results down to **0.85 GB VRAM**.

| Metric | Llama-3-8B (Official) | **Qwen3-0.6B Adapter (Ours)** |
| :--- | :---: | :---: |
| **Total VRAM (Encoder + Kimodo)** | ~17.2 GB | **2.43 GB** *(~7× smaller)* |
| **Download Size (Encoder)** | ~16.1 GB | **~1.27 GB** *(67 MB adapter + 1.2 GB Qwen base)* |
| **TMR Text-Motion Similarity** | 0.8329 | **0.8226** *(98.8%)* |
| **TMR R@1 / R@5 / R@10** | 67.2% / 93.8% / 96.9% | **67.2% / 93.8% / 95.3%** |
| **Median Retrieval Rank** | 1.0 | **1.0** |
| **Motion Similarity vs. Llama** | 1.0000 | **0.9046** *(MPJPE `0.232 m`)* |

<details>
<summary><strong>What do these metrics mean?</strong></summary>

- **Total VRAM (Encoder + Kimodo):** GPU memory used to hold both the text encoder and the frozen Kimodo motion model together.
- **Download Size (Encoder):** Disk download required for the text encoder weights (`adapter.safetensors` + base `Qwen3-Embedding-0.6B` vs. Llama-3-8B).
- **TMR Text-Motion Similarity:** Cosine similarity (0–1, higher is better) scored by NVIDIA's independent `TMR-SOMA-RP-v1` model measuring how well the generated 3D animation matches the text prompt.
- **TMR R@1 / R@5 / R@10:** Retrieval accuracy across all 64 generated animations - given a text prompt, how often the matching animation ranks #1 (`R@1`), in the top 5 (`R@5`), or top 10 (`R@10`) out of 64.
- **Median Retrieval Rank:** Median position of the true animation when ranked against all 64 prompts (`1.0` is the best possible score).
- **Motion Similarity vs. Llama (MPJPE):** How closely Qwen's generated animation matches Llama's when given the exact same random seed - measured in TMR motion space (`0.9046`) and average 3D joint distance in meters (`MPJPE = 0.232 m`).

</details>

</details>

<details>
<summary><strong>Quantization Benchmarks</strong></summary>

4×4 precision sweep (`bf16`, `fp16`, `q8`, `q4`) for both Qwen3-0.6B and Kimodo on 32 complex multi-phase prompts (10 s / 300 frames each):

[![4×4 Quantization Grid](./assets/quant_grid.svg)](https://huggingface.co/spaces/ubaada/kimodo-qwen-demo)

👉 **[Compare all 16 precision combos live in 3D on Hugging Face Spaces →](https://huggingface.co/spaces/ubaada/kimodo-qwen-demo)**

</details>



<details>
<summary><strong>More script options</strong></summary>

Make a move once, then reuse it on as many characters as you like (the second step is instant and doesn't need a GPU):

```bash
# 1. Turn a prompt into a reusable motion file
python kimodo_glb.py generate --prompt "A person walks forward confidently." --out walk.npz --quant q4

# 2. Put that motion on any character (pass --clip several times to add several moves)
python kimodo_glb.py bake --glb my_character.glb --clip walk.npz --out my_character_walking.glb
```

- `--anims-only` - save just the animation (a tiny ~50 KB file, no character model inside)
- `--bone-map map.json` - if a character's skeleton isn't recognised automatically, say which bone is which
- `--frames 300` - longer animation (30 frames = 1 second)

</details>

<details>
<summary><strong>Reproducing Training & Quantization Notes</strong></summary>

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

- **Quantization notes:** Running Kimodo in `bf16` is **2.5× faster** and half the VRAM of `fp32`. Avoid `bitsandbytes` `q8` (`LLM.int8()`) on Kimodo - per-step activation quantization compounds across 50 diffusion steps, whereas weight-only `q4` (NF4 + `bf16` compute) holds up cleanly down to **0.85 GB total VRAM** (~20× smaller than baseline).

</details>

<details>
<summary><strong>License</strong></summary>

Apache-2.0

</details>
