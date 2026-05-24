---
name: model-compression-pipeline
description: Use when setting up ML model compression (layer pruning + quantization) on Windows-to-Windows remote GPU server, installing CUDA PyTorch, running WMT translation model optimization, or debugging fbgemm.dll / bitsandbytes / device_map issues
---

# Model Compression Pipeline — WMT 2026

## Overview

End-to-end pipeline for compressing LLMs via layer pruning + mixed-precision quantization, targeting translation quality preservation. Designed for Windows-to-Windows remote execution over direct Ethernet.

**Tech stack:** PyTorch CUDA, Transformers, BitsAndBytes, Accelerate, SentencePiece, SacreBLEU
**Target model:** Qwen3-8B (36 layers), ~5B after compression
**Server:** RTX 3080 (10 GB VRAM), limited to 180W / 1500MHz for stability

## Quick Reference

| Stage       | What                                      | Time (GPU) | Time (CPU-offload) |
| ----------- | ----------------------------------------- | ---------- | ------------------ |
| 1. Data     | Load test/calibration data                | <1s        | <1s                |
| 2. Score    | Layer importance via perplexity or chrF++ | 2-5 min    | 30-60 min          |
| 3. Prune    | Remove layers + healing                   | ~30s       | ~30s               |
| 4. Quantize | 8-bit attn / 4-bit FF (NF4)               | ~2 min     | ~5 min             |
| 5. Evaluate | chrF++ / COMET on test sets               | 1-5 min    | 10-30 min          |

## Server Connection

```python
import paramiko
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('<YOUR_SERVER_IP>', username='<YOUR_USERNAME>', password='<YOUR_PASSWORD>', timeout=15)
```

**Python path on server:** `C:\Program Files\Python312\python.exe`
**Model path on server:** `C:\Users\<YOUR_USERNAME>\Qwen3-8B\`
**Project path on server:** `C:\Users\<YOUR_USERNAME>\wmt_proj\`

### Exec commands safely (Windows escaping):

```python
# Always use raw strings
cmd = r'"C:\Program Files\Python312\python.exe" C:\Users\<YOUR_USERNAME>\script.py'
stdin, stdout, stderr = ssh.exec_command(cmd)
```

## CUDA Torch Installation (Windows)

### The fbgemm.dll problem:

- torch 2.4.0+cu124: fbgemm.dll WinError 126 on Windows 11 build 26200
- torch 2.6.0+cu124: **WORKS** on Windows 11 build 26200
- torch 2.12.0+cpu: Works but no GPU acceleration

### Download from Chinese mirrors:

```bash
curl -L -o torch.whl -C - --retry 15 --retry-delay 10 \
  "https://mirrors.aliyun.com/pytorch-wheels/cu124/torch-2.6.0%2Bcu124-cp312-cp312-win_amd64.whl"
```

- File: ~2.53 GB
- Use `-C -` for resume support (Aliyun drops connections frequently)

### Install + verify:

```bash
"C:\Program Files\Python312\python.exe" -m pip install --force-reinstall --no-deps torch.whl
"C:\Program Files\Python312\python.exe" -c "import torch; print(torch.cuda.is_available())"
```

## Model Loading Strategies (RTX 3080 10GB)

### bf16 + device_map="auto" (fast load, slow inference)

```python
model = AutoModelForCausalLM.from_pretrained(
    path, torch_dtype=torch.bfloat16, device_map="auto"
)
# ~15/36 layers on GPU, rest on CPU
# Load: ~10s, Inference: VERY slow (CPU layers bottleneck)
```

### 4-bit NF4 (slow load, fast inference) — RECOMMENDED

```python
from transformers import BitsAndBytesConfig
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)
model = AutoModelForCausalLM.from_pretrained(
    path, quantization_config=bnb, device_map="auto"
)
# Full model on GPU (~4-5 GB VRAM)
# Load: 2-5 min (CPU quantization), Inference: FAST (~50-100 tok/s)
```

### 8-bit (balanced)

```python
bnb = BitsAndBytesConfig(load_in_8bit=True)
# ~8 GB VRAM, fits in 10 GB
# Good middle ground if 4-bit quality loss is too high
```

## Pipeline Stages

### Stage 2: Layer Importance Scoring

**Perplexity-based (FAST, recommended for MVP):**

```python
def score_layer_ppl(model, tokenizer, texts, layer_idx):
    """Measure perplexity increase when bypassing a layer."""
    # Bypass layer: set forward to identity
    original = model.model.layers[layer_idx].forward
    model.model.layers[layer_idx].forward = lambda x, *a, **kw: (x,)

    # Compute perplexity on calibration texts
    total_loss = 0; total_tokens = 0
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
        total_loss += outputs.loss * inputs["input_ids"].shape[1]
        total_tokens += inputs["input_ids"].shape[1]

    model.model.layers[layer_idx].forward = original
    return math.exp(total_loss / total_tokens)
```

**chrF++ based (SLOW, accurate):**

```python
# Uses sacrebleu.sentence_chrf
# Requires: model.generate() for each layer x each sentence
# 36 layers x 6 sentences x 128 tokens = 216 generations
# Use only when perplexity ranking is insufficient
```

### Stage 3: Layer Pruning + Healing

```python
from prune import prune_layers, select_layers_by_threshold

# Select layers to remove (keep first 2 + last 2 always)
layers_to_keep = select_layers_by_threshold(
    importance_scores, target_compression=0.375,
    force_keep_first=2, force_keep_last=2
)
# 36 layers -> ~22 layers (37.5% removed)

# Prune with healing (calibrates remaining layer transitions)
prune_layers(model_path, output_path, layers_to_keep, healing_texts)
```

Healing: adjusts first layer after each gap to absorb removed layers' transformation via MSE loss minimization (50 steps, lr=1e-5, 4 samples/batch).

### Stage 4: Mixed-Precision Quantization

```python
from quantize import quantize_mixed_precision
model = quantize_mixed_precision(pruned_path, output_path,
                                  attention_bits=8, ff_bits=4)
```

## Common Issues & Fixes

| Symptom                                                | Cause                                         | Fix                                               |
| ------------------------------------------------------ | --------------------------------------------- | ------------------------------------------------- |
| `WinError 126` on fbgemm.dll                           | torch 2.4.0 incompatible with Win11 26200     | Use torch 2.6.0+cu124                             |
| `ModuleNotFoundError: No module named 'layer_scoring'` | Running `python -m src.pipeline` outside src/ | `cd src && python pipeline.py`                    |
| `TypeError: got unexpected keyword argument`           | argparse dest doesn't match function param    | Add `dest=` to all argparse args                  |
| `UnicodeDecodeError` on JSON                           | Windows cp1252 default encoding               | `open(path, encoding="utf-8")`                    |
| `charmap` encode error printing                        | Unicode chars in console                      | Pass `PYTHONIOENCODING=utf-8` or redirect to file |
| `Some parameters on meta device`                       | device_map="auto" offloaded to CPU            | Use 4-bit/8-bit loading to fit GPU                |
| SSH connection drops during long ops                   | Server sleep/crash                            | Set `timeout=30` on connect, add keepalive        |
| Server unreachable after crash                         | PC2 powered off                               | Physical restart or Wake-on-LAN                   |

## File Transfer Pattern

```python
sftp = ssh.open_sftp()
# Transfer single file
sftp.put(local_path, remote_path)
# Transfer text as file (avoid escaping hell)
sftp.putfo(BytesIO(content.encode('utf-8')), remote_path)
# Create dir (ignore if exists)
try: sftp.mkdir(dir_path)
except: pass
sftp.close()
```

## Requirements (server)

```
torch==2.6.0+cu124
transformers>=4.40
bitsandbytes>=0.45
accelerate>=1.0
sentencepiece>=0.2
sacrebleu>=2.4
numpy>=1.26
paramiko>=3.0
```

## Project Structure

```
wmt_proj/
  src/
    pipeline.py       # Main CLI orchestrator (5 stages)
    layer_scoring.py  # LayerImportanceScorer class
    prune.py          # prune_layers + select_layers_by_threshold
    quantize.py       # Mixed-precision via BitsAndBytes
    evaluate.py       # TranslationEvaluator (chrF++, COMET)
  data/
    {pair}_calibration.txt   # tab-separated source\treference
    {pair}_test.json         # [{"source": ..., "reference": ...}]
  output/
    scores_{pair}.json
    pruned_model/
    quantized_model/
    results_{pair}.json
    summary.json
```

## Key Config for RTX 3080 (limited)

```python
# GPU was limited for stability:
# Power: 180W, Clock: 1500MHz, Fan: 100%
# This reduces VRAM bandwidth -> accelerate offloads more to CPU
# Use 4-bit loading to compensate
```
