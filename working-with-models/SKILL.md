---
name: working-with-models
description: Comprehensive skill for working with ML models — downloading, loading, inference, compression (pruning + quantization), evaluation, GPU management, and offline server setup. Covers HuggingFace, ModelScope, Ollama, BitsAndBytes, SparseGPT, NMCG, and chrF++ evaluation. Use when downloading models, running inference, compressing models for deployment, setting up GPU servers, or debugging CUDA/torch issues.
---

# Working with ML Models

End-to-end guide for downloading, loading, running, compressing, and evaluating large language models. Covers Windows and Linux with NVIDIA GPU.

**Tech stack:** PyTorch CUDA, Transformers, BitsAndBytes, Accelerate, Ollama, SacreBLEU, SentencePiece

---

## 1. Quick Reference

| Task | Tool/Method | Time |
|------|-------------|------|
| Download from HF | `huggingface_hub.snapshot_download()` with `resume=True` | 20-60 min (16 GB) |
| Download from ModelScope | `modelscope.snapshot_download()` with `HF_ENDPOINT` mirror | 15-40 min |
| Download with resume | `curl -C - --retry 15` | Varies |
| Load bf16 (fast load, slow inference) | `device_map="auto"`, `torch_dtype=bfloat16` | ~10s |
| Load 4-bit NF4 (slow load, fast inference) | `BitsAndBytesConfig(load_in_4bit=True)` | 2-5 min |
| Load 8-bit (balanced) | `BitsAndBytesConfig(load_in_8bit=True)` | ~1 min |
| Inference via Ollama | `ollama create` + Modelfile | Setup: 5 min |
| Inference via transformers | `model.generate()` | ~50-100 tok/s (4-bit) |
| NMCG compression | `src/nmcg.py` — train gate per layer | ~1 min/layer |
| Layer pruning + healing | `src/prune.py` | ~30s |
| SparseGPT 2:4 | `src/sparsegpt.py` | ~2 min |
| Quantization 8/4-bit | BitsAndBytes `quantize_mixed_precision()` | ~2 min |
| chrF++ evaluation | `sacrebleu.sentence_chrf()` | 1-5 min |
| GPU power limit | `nvidia-smi -pl 180` | Instant |

---

## 2. Model Download

### HuggingFace (standard)

```python
from huggingface_hub import snapshot_download

snapshot_download(
    "CohereForAI/aya-expanse-8b",
    local_dir="<YOUR_MODEL_PATH>",
    resume_download=True,
    max_workers=4,
    token="<YOUR_HF_TOKEN>"  # only for gated models
)
```

### HuggingFace mirror (China — hf-mirror.com)

```python
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from huggingface_hub import snapshot_download
snapshot_download(
    "CohereForAI/aya-expanse-8b",
    local_dir="<YOUR_MODEL_PATH>",
    resume_download=True,
    token="<YOUR_HF_TOKEN>"
)
```

### ModelScope (Chinese mirror, no VPN needed)

```python
from modelscope import snapshot_download

snapshot_download(
    "Qwen/Qwen3-8B",
    cache_dir="<YOUR_MODEL_PATH>",
    resume_download=True
)
```

### curl with resume (most reliable for large files)

```bash
curl -L -o model.safetensors -C - --retry 15 --retry-delay 10 \
  "https://hf-mirror.com/CohereForAI/aya-expanse-8b/resolve/main/model-00001-of-00004.safetensors"
```

- `-C -` resumes interrupted downloads
- `--retry 15` retries on connection drops (common with Chinese mirrors)
- `--retry-delay 10` waits 10s between retries

### Parallel download (multiple files simultaneously)

```python
import threading
import subprocess

def download_file(url, output):
    subprocess.run([
        "curl", "-L", "-o", output, "-C", "-",
        "--retry", "15", "--retry-delay", "10", url
    ])

threads = []
for i, url in enumerate(file_urls):
    t = threading.Thread(target=download_file, args=(url, f"model-0000{i+1}.safetensors"))
    t.start()
    threads.append(t)

for t in threads:
    t.join()
```

### Aya Expanse 8B specific notes

- 4 safetensors files x ~4.9 GB = ~16 GB total
- Architecture: CohereForCausalLM, 32 layers, GQA (32Q/8KV)
- Multilingual (23 languages), instruction-tuned
- Download speed from hf-mirror.com: ~2 MB/s, ETA 3-4 hours

---

## 3. Model Loading Strategies

Choose based on available VRAM:

| VRAM | Strategy | Load Time | Inference Speed |
|------|----------|-----------|-----------------|
| 4-6 GB | 4-bit NF4 + double quant | 2-5 min | Fast (50-100 tok/s) |
| 8-10 GB | 8-bit | ~1 min | Medium |
| 10-16 GB | bf16 + device_map="auto" | ~10s | Slow (CPU layers bottleneck) |
| 24+ GB | bf16 direct to GPU | ~10s | Fastest |

### bf16 + device_map="auto" (fast load, slow inference)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "<YOUR_MODEL_PATH>",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
# ~15/36 layers on GPU (10 GB VRAM), rest on CPU
# Load: ~10s, Inference: slow due to CPU layers
```

### 4-bit NF4 (recommended for <=10 GB VRAM)

```python
from transformers import BitsAndBytesConfig

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)
model = AutoModelForCausalLM.from_pretrained(
    "<YOUR_MODEL_PATH>",
    quantization_config=bnb,
    device_map="auto"
)
# Full model fits in ~4-5 GB VRAM
# Load: 2-5 min (CPU quantization), Inference: fast (~50-100 tok/s)
```

**Why NF4 over FP4:** NormalFloat 4-bit is information-theoretically optimal for normally distributed weights. Double quantization saves ~0.4 bits/parameter by quantizing the quantization constants.

### 8-bit (balanced)

```python
bnb = BitsAndBytesConfig(load_in_8bit=True)
model = AutoModelForCausalLM.from_pretrained(
    "<YOUR_MODEL_PATH>",
    quantization_config=bnb,
    device_map="auto"
)
# ~8 GB VRAM, fits in 10 GB
# Good middle ground if 4-bit quality loss is too high
```

### CPU offload (no GPU)

```python
model = AutoModelForCausalLM.from_pretrained(
    "<YOUR_MODEL_PATH>",
    torch_dtype=torch.float32,
    device_map={"": "cpu"}
)
# Very slow but works anywhere
```

---

## 4. Inference

### Via Ollama (GGUF format)

**Modelfile** for creating an Ollama model:

```dockerfile
FROM <YOUR_MODEL_PATH>/model.gguf

TEMPLATE """
{{ if .System }}<|SYSTEM|>{{ .System }}<|END_SYSTEM|>
{{ end }}{{ if .Prompt }}<|USER|>{{ .Prompt }}<|END_USER|>
{{ end }}<|ASSISTANT|>
"""

PARAMETER temperature 0.3
PARAMETER top_p 0.9
PARAMETER top_k 50
PARAMETER num_predict 512
PARAMETER stop "<|END_OF_TURN_TOKEN|>"
```

```bash
ollama create my-model -f Modelfile
ollama run my-model
```

### Via transformers.generate()

```python
def translate(model, tokenizer, text, src_lang="English", tgt_lang="German",
              max_new_tokens=256, temperature=0.1):
    prompt = f"Translate from {src_lang} to {tgt_lang}:\n{src_lang}: {text}\n{tgt_lang}:"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )

    # Decode only the new tokens
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()
```

### Batch inference (multiple texts)

```python
def translate_batch(model, tokenizer, texts, src_lang, tgt_lang, batch_size=4):
    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        prompts = [f"Translate from {src_lang} to {tgt_lang}:\n{src_lang}: {t}\n{tgt_lang}:"
                   for t in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True,
                          truncation=True, max_length=128).to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=256,
                                     temperature=0.1, do_sample=True)
        decoded = tokenizer.batch_decode(outputs[:, inputs.input_ids.shape[1]:],
                                         skip_special_tokens=True)
        results.extend([d.strip() for d in decoded])
    return results
```

### Model-specific prompt formats

**Aya Expanse 8B:**
```
<|SYSTEM|>You are a translator.<|END_SYSTEM|>
<|USER|>Translate from English to German:
English: {text}
German:<|END_USER|>
<|ASSISTANT|>
```

**Qwen3-8B (base model — NOT for translation):**
Qwen3-8B is a base model and cannot translate even with few-shot prompts. chrF++ scores near zero. Use only for research/compression experiments. For translation, use Aya Expanse or another instruction-tuned model.

---

## 5. Compression Pipeline

Five-stage pipeline for reducing model size while preserving translation quality.

### Stage 1: NMCG (Neural Multiplexed Coding with Gates)

Replaces square linear layers with M physical neurons x K modes = MxK effective outputs.

**Architecture:**
- `weight`: (M, d_in) — shared base weight per neuron
- `mode_weight`: (K, d_in) — directional deltas shared across neurons
- `mode_bias`: (M, K) — per-mode bias
- `mode_scale`: (M, K) — per-mode output scale
- Gate: low-rank (d_in -> rank=16 -> K) with learnable temperature
- `log_temperature`: learnable inverse temperature (clamped 0.1-10.0)

```python
from nmcg import MultiplexedLinear, train_gate, init_multiplexed_from_linear

# Apply to attention projections (q_proj, k_proj, v_proj, o_proj)
# K=4 modes per neuron, M=N/4 physical neurons -> 75% compression on square matrices
mp = init_multiplexed_from_linear(original_linear, groups, K=4, gate_rank=16)
mp = mp.to(device)

# Train gate on calibration data (300 steps, lr=1e-3)
train_gate(mp, calibrator_fn, steps=300, lr=1e-3)
```

**Results on Qwen3-8B layer 0 q_proj:**
- 74.7% compression (16.78M -> 4.25M params, 3.9x smaller)
- Cosine similarity: 0.631 after 500 training steps

**Critical:** Collect per-layer activations via forward pass for layers > 0. Using embedding-space data for deeper layers produces cosine similarity near zero (0.03-0.05).

**K values by projection type:**
- q_proj, k_proj: K=4 (square matrices)
- v_proj: K=4 (square matrices)
- o_proj: K=4 (square matrices)
- gate_proj, up_proj: K=8 (FFN expands, more modes needed)
- down_proj: K=4 (FFN contracts)

### Stage 2: Layer Pruning

Remove transformer layers while minimizing quality loss.

```python
from prune import prune_layers, select_layers_by_threshold

# Score layers by perplexity increase when bypassed
def score_layer_ppl(model, tokenizer, texts, layer_idx):
    original = model.model.layers[layer_idx].forward
    model.model.layers[layer_idx].forward = lambda x, *a, **kw: (x,)
    total_loss = 0; total_tokens = 0
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
        total_loss += outputs.loss * inputs["input_ids"].shape[1]
        total_tokens += inputs["input_ids"].shape[1]
    model.model.layers[layer_idx].forward = original
    return math.exp(total_loss / total_tokens)

# Select and prune (keep first 2 + last 2 always, max 2 consecutive removals)
layers_to_keep = select_layers_by_threshold(
    importance_scores, target_compression=0.375,
    force_keep_first=2, force_keep_last=2, max_consecutive=2
)
# 32 layers -> ~20 layers (37.5% removed)

prune_layers(model_path, output_path, layers_to_keep, healing_texts)
```

**Healing:** After pruning, the first layer after each gap is fine-tuned via MSE loss to absorb removed layers' transformation (50 steps, lr=1e-5, 4 samples/batch). This bridges the representation gap created by missing layers.

**Rules:**
- Always keep first 2 and last 2 layers
- Max 2 consecutive layers removed (distributed pruning)
- Score via perplexity (fast) or chrF++ drop (accurate but slow)

### Stage 3: Head Pruning

Remove low-importance attention heads.

```python
from head_prune import score_heads_by_output_magnitude, prune_heads_by_score

# Score heads by L2 norm of output contribution on calibration data
scores = score_heads_by_output_magnitude(model, calib_loader, num_samples=64)

# Prune 20% of heads (keep 80%)
model = prune_heads_by_score(model, scores, keep_fraction=0.80)
```

### Stage 4: SparseGPT 2:4

Structured 2:4 sparsity — exactly 2 non-zero values in every group of 4.

```python
from sparsegpt import apply_sparsegpt_to_model

# Hessian-based pruning with compensation
model = apply_sparsegpt_to_model(model, calib_loader, sparsity=0.5)
```

**Important:** Custom SparseGPT implementation requires careful compensation step debugging. Hessian computation uses `H = X^T @ X` on calibration data. The compensation step adjusts remaining weights to minimize output error. If the compensation is incorrect, quality drops severely.

### Stage 5: Mixed-Precision Quantization

```python
from quantize import quantize_mixed_precision

# 8-bit attention / 4-bit FF (recommended for translation quality)
model = quantize_mixed_precision(model, attention_bits=8, ff_bits=4)
```

**Bit allocation strategies:**

| Strategy | Attention | FFN | VRAM | Quality |
|----------|-----------|-----|------|---------|
| Conservative | 8-bit | 4-bit | ~5 GB | Best |
| Balanced | 6-bit | 3-bit | ~3.5 GB | Good |
| Aggressive | 4-bit | 3-bit | ~2.5 GB | Acceptable |

**Why mixed precision works:** Attention layers are more sensitive to quantization error (they route information). FFN layers are more redundant and can tolerate lower precision. This asymmetric allocation preserves quality better than uniform quantization.

---

## 6. Mixed-Precision Quantization Details

### BitsAndBytes 4-bit NF4 (recommended)

```python
from transformers import BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)
```

**NF4 (NormalFloat 4-bit):** Information-theoretically optimal 4-bit data type for normally distributed weights. Weights are assumed to follow N(0, sigma^2) and quantile-quantized to 4 bits.

**Double Quantization:** Quantizes the per-block quantization constants (saved as FP32) down to FP8, saving ~0.4 bits per parameter.

### 6-bit / 3-bit via custom quantizers

```python
from quantize_v2 import quantize_layer_v2

# 6-bit attention: uniform quantization (simple, fast)
model = quantize_layer_v2(model, target_layer="self_attn", bits=6, method="uniform")

# 3-bit FFN: quantile quantization (data-dependent, better for low bits)
model = quantize_layer_v2(model, target_layer="mlp", bits=3, method="quantile")
```

**Uniform vs Quantile:**
- Uniform: equal-sized bins between min and max. Fast, works well at 6+ bits.
- Quantile: bins sized so each contains equal number of values. Better at 3-4 bits, slower.

### Weight Clustering (K-means K=256)

```python
from cluster import apply_clustering_to_model

# K=256 clusters -> 8-bit indices -> 4x compression from FP16 weights
model = apply_clustering_to_model(model, K=256)
```

**Warning:** Combining K-means clustering with BitsAndBytes quantization ("double quantization") destroys model quality. Tested and excluded from the WMT 2026 final pipeline. Use clustering OR quantization, not both.

---

## 7. Evaluation

### chrF++ (recommended for translation)

```python
import sacrebleu

def evaluate_chrf(model, tokenizer, test_data, src_lang, tgt_lang):
    """chrF++ evaluation with SacreBLEU."""
    scores = []
    for item in test_data:
        source = item["source"]
        reference = item["reference"]
        hypothesis = translate(model, tokenizer, source, src_lang, tgt_lang)

        # chrF++ with word_order=2 (character n-grams + word n-grams)
        score = sacrebleu.sentence_chrf(
            hypothesis=hypothesis,
            references=[reference],
            word_order=2  # chrF++
        )
        scores.append(score.score)

    return {
        "chrF++_avg": sum(scores) / len(scores),
        "min": min(scores),
        "max": max(scores),
        "scores": scores
    }
```

### BLEU

```python
bleu = sacrebleu.sentence_bleu(hypothesis, [reference])
```

### COMET (reference-based, requires GPU)

```python
from comet import download_model, load_from_checkpoint

model_path = download_model("Unbabel/wmt22-comet-da")
comet_model = load_from_checkpoint(model_path)

data = [{"src": src, "mt": hyp, "ref": ref}]
scores = comet_model.predict(data, batch_size=8, gpus=1)
```

### Test data format

```json
[
  {"source": "Hello world", "reference": "Hallo Welt"},
  {"source": "How are you?", "reference": "Wie geht es dir?"}
]
```

Calibration data format (tab-separated):
```
Hello world	Hallo Welt
How are you?	Wie geht es dir?
```

---

## 8. GPU Management

### Power limit

```bash
nvidia-smi -pl <WATTS>
# Example: limit RTX 3080 to 180W
nvidia-smi -pl 180
```

### Clock lock (prevents clock fluctuation)

```bash
nvidia-smi -lgc <MIN_CLOCK>,<MAX_CLOCK>
# Example: lock at 1500 MHz
nvidia-smi -lgc 1500,1500
```

### Monitoring

```bash
# Continuous monitoring (updates every 2s)
nvidia-smi dmon -s pucvmet -d 2

# Snapshot
nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used,power.draw \
           --format=csv
```

### Fan control (Windows — NVIDIA Inspector)

```bash
# Set fan to 100%
"C:\path\to\nvidiaInspector.exe" -setFanSpeed:0,100

# Set fan to auto
"C:\path\to\nvidiaInspector.exe" -setFanSpeed:0,auto
```

### Persistence via Windows Task Scheduler (on boot)

Create a scheduled task to apply power/clock/fan settings at boot:

```xml
<!-- nvidia_gpu_startup.xml -->
<Trigger>
  <BootTrigger>
    <Delay>PT2M</Delay>  <!-- 2 min delay for driver init -->
  </BootTrigger>
</Trigger>
<Action>
  <!-- Run batch file with nvidia-smi + nvidiaInspector commands -->
</Action>
```

### Pre-inference checklist

```bash
# 1. Check GPU is available
python -c "import torch; print(torch.cuda.is_available())"

# 2. Check VRAM free
nvidia-smi --query-gpu=memory.free --format=csv,noheader

# 3. Clear GPU cache
python -c "import torch; import gc; gc.collect(); torch.cuda.empty_cache()"

# 4. Check power/clock settings
nvidia-smi --query-gpu=power.limit,clocks.max.graphics --format=csv
```

### GPU stability tips

- RTX 3080 10 GB: power limit 180W, clock lock 1500MHz prevents crashes
- Always `torch.cuda.empty_cache()` and `gc.collect()` between tests
- `CUDA_LAUNCH_BLOCKING=1` helps debug async CUDA errors
- "GPU is lost. Reboot the system to recover this GPU" — requires full system reboot
- For long-running experiments, disable Windows sleep: `powercfg /change standby-timeout-ac 0`

---

## 9. Offline Server Setup

### SSH key setup (Windows server)

```bash
# On client — generate key (no passphrase)
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ""

# Copy to server
scp ~/.ssh/id_ed25519.pub <YOUR_USERNAME>@<YOUR_SERVER_IP>:C:\Users\<YOUR_USERNAME>\Desktop\key.pub

# On server — install key for admin
mkdir C:\Users\<YOUR_USERNAME>\.ssh
type C:\Users\<YOUR_USERNAME>\Desktop\key.pub >> C:\Users\<YOUR_USERNAME>\.ssh\authorized_keys

# Windows-specific: for Administrator accounts, use:
type C:\Users\<YOUR_USERNAME>\Desktop\key.pub >> C:\ProgramData\ssh\administrators_authorized_keys
```

### Offline Python installation

```bash
# Download Python embeddable package on online machine
# https://www.python.org/downloads/windows/

# Extract to server
unzip python-3.12-embed-amd64.zip -d "C:\Program Files\Python312"

# Add to PATH
setx PATH "%PATH%;C:\Program Files\Python312;C:\Program Files\Python312\Scripts"
```

### Offline PyTorch CUDA installation

```bash
# 1. Download wheels on online machine
# From: https://download.pytorch.org/whl/cu124
# Or Chinese mirror: https://mirrors.aliyun.com/pytorch-wheels/cu124/

# 2. Copy wheels to server via SCP/SFTP

# 3. Install on server
python -m pip install --no-index --find-links=<YOUR_WHEELS_DIR> torch transformers bitsandbytes accelerate

# Or install single wheel:
python -m pip install --force-reinstall --no-deps <YOUR_WHEELS_DIR>\torch-2.6.0+cu124-cp312-cp312-win_amd64.whl
```

### Python SSH automation

```python
import paramiko

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('<YOUR_SERVER_IP>', username='<YOUR_USERNAME>',
            password='<YOUR_PASSWORD>', timeout=15)

# Execute command (Windows — use raw strings)
cmd = r'"C:\Program Files\Python312\python.exe" C:\Users\<YOUR_USERNAME>\script.py'
stdin, stdout, stderr = ssh.exec_command(cmd)

# Read output
print(stdout.read().decode())
print(stderr.read().decode())

# SFTP file transfer
sftp = ssh.open_sftp()
sftp.put('local_file.py', 'C:\Users\<YOUR_USERNAME>\remote_file.py')

# Transfer text without escaping hell
from io import BytesIO
sftp.putfo(BytesIO(script_content.encode('utf-8')), 'C:\Users\<YOUR_USERNAME>\script.py')

sftp.close()
ssh.close()
```

### Install Python packages on offline server

```bash
# On online machine — download with dependencies
pip download -d <YOUR_WHEELS_DIR> transformers accelerate bitsandbytes sentencepiece sacrebleu

# Copy wheels dir to server, then install:
python -m pip install --no-index --find-links=<YOUR_WHEELS_DIR> transformers accelerate bitsandbytes sentencepiece sacrebleu
```

---

## 10. Common Issues & Fixes

| Symptom | Cause | Fix |
|---------|-------|-----|
| `WinError 126` on `fbgemm.dll` | torch 2.4.0 incompatible with Windows 11 build 26200 | Use torch 2.6.0+cu124 |
| `ImportError: DLL load failed` on `torch/lib/*.dll` | Missing VC++ redistributables | Install VC++ 2015-2022 redist |
| `CUDA out of memory` (8B model on 10 GB GPU) | bf16 model too large | Use 4-bit NF4 loading |
| `Some parameters on meta device` | `device_map="auto"` offloaded to CPU, can't access | Load with 4-bit quantization |
| `ModuleNotFoundError: No module named 'bitsandbytes'` | bitsandbytes not installed or wrong CUDA version | `pip install bitsandbytes>=0.45` |
| `GPU is lost. Reboot the system to recover this GPU` | GPU crash from overclock/overheat | Reboot, lower power limit, lock clock |
| `torch.cuda.is_available()` returns False | Wrong torch build (CPU-only) | Install `torch-2.6.0+cu124` wheel |
| `UnicodeDecodeError` on JSON file | Windows cp1252 default encoding | `open(path, encoding="utf-8")` |
| `UnicodeEncodeError` printing to console | Unicode chars in Windows console | Set `PYTHONIOENCODING=utf-8` or redirect output to file |
| SSH connection drops during long ops | Server sleep/crash or network timeout | Set `timeout=30`, add keepalive, disable sleep |
| Download corrupt / HTTP 416 | Partial download with wrong range | Delete partial file, re-download |
| `TqdmWarning: clamping` on 4-bit load | Expected — quantization rounds values to 4-bit range | Can be ignored |
| chrF++ near zero for Qwen3-8B | Qwen3-8B is base model, not instruction-tuned | Use Aya Expanse 8B or instruction-tuned model |
| NMCG cosine < 0.05 on layers > 0 | Calibrator uses embedding-space data for deep layers | Collect per-layer activations via forward pass |
| Double quantization destroys quality | K-means clustering + BnB quantization conflict | Use only one method |
| `Curl error 56: Failure when receiving data` | Chinese mirror drops connection | Use `--retry 15 --retry-delay 10` with `-C -` |
| Server unreachable after crash | PC powered off | Physical restart or Wake-on-LAN |

### Debugging workflow

1. Check GPU: `nvidia-smi` — is GPU visible? VRAM free?
2. Check torch: `python -c "import torch; print(torch.cuda.is_available())"`
3. Check CUDA version: `python -c "import torch; print(torch.version.cuda)"`
4. Check model loads: `python -c "from transformers import AutoModel; ..."`
5. Test inference on 1 sample: `model.generate(**inputs, max_new_tokens=10)`
6. Test with `CUDA_LAUNCH_BLOCKING=1` for async error details

### Requirements

```
torch>=2.6.0+cu124
transformers>=4.40
bitsandbytes>=0.45
accelerate>=1.0
sentencepiece>=0.2
sacrebleu>=2.4
numpy>=1.26
paramiko>=3.0
huggingface_hub>=0.20
modelscope>=1.10
comet>=2.0  # optional, for COMET evaluation
```
