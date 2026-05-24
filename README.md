# Claude Code ML Skills

Three hand-built [Claude Code](https://claude.ai/code) skills for ML model compression, GPU management, and Windows SSH remote setup.

## Skills

### 1. model-compression-pipeline

End-to-end LLM compression via layer pruning + mixed-precision quantization for translation quality preservation. Windows-to-Windows remote GPU execution.

**Covers:** PyTorch CUDA, BitsAndBytes 4-bit NF4, perplexity-based layer scoring, pruning with healing, mixed-precision quantization, chrF++ evaluation, RTX 3080 GPU tuning, fbgemm.dll debugging.

### 2. windows-ssh-remote-setup

Connect two Windows PCs over direct Ethernet for headless SSH remote computation.

**Covers:** OpenSSH Server install (online + offline EXE), static IP, SSH key auth (`administrators_authorized_keys`), Wake-on-LAN, auto-login, CPU stress testing, PyInstaller EXE builder.

### 3. working-with-models

Complete ML model lifecycle — download, load, inference, compression, evaluation, GPU management, offline server setup.

**Covers:** HuggingFace/ModelScope download with resume, 4-bit NF4 / 8-bit / bf16 loading strategies, Ollama GGUF + transformers.generate() inference, 5-stage compression pipeline (NMCG, layer prune, head prune, SparseGPT, mixed-precision quantization), chrF++ / BLEU / COMET evaluation, GPU power/clock/fan management, 16 common bugs with fixes.

## Installation

```bash
# Clone into your Claude Code skills directory
mkdir -p ~/.claude/skills
cp -r model-compression-pipeline ~/.claude/skills/
cp -r windows-ssh-remote-setup ~/.claude/skills/
cp -r working-with-models ~/.claude/skills/
```

Restart Claude Code — skills auto-discover and activate when relevant.

## Usage

Once installed, ask Claude Code:

- "Set up model compression with layer pruning and 4-bit quantization"
- "Connect two Windows PCs over direct Ethernet for SSH"
- "Download Qwen3-8B from ModelScope and load it in 4-bit"
- "My GPU keeps crashing during inference — diagnose it"
- "Evaluate chrF++ on my translation test set"

## Requirements

The skills provide guidance. Actual tools must be installed separately:

```
torch>=2.6.0+cu124
transformers>=4.40
bitsandbytes>=0.45
accelerate>=1.0
sentencepiece>=0.2
sacrebleu>=2.4
```

## License

MIT
