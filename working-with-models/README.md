# working-with-models — Claude Code Skill

A Claude Code skill that supercharges your AI assistant with expert knowledge for the complete ML model lifecycle.

## What This Skill Enables

When loaded, Claude Code can guide you through:

- **Model Download** — HuggingFace, hf-mirror.com (China), ModelScope (Alibaba), parallel shard download with resume
- **Model Loading** — bf16, 8-bit, 4-bit NF4 quantization with BitsAndBytes, VRAM sizing guide for 1B through 70B parameters
- **Inference** — Ollama GGUF setup, transformers.generate() with translation prompts for multiple language pairs
- **Compression Pipeline** — 5-stage: scoring, layer pruning, healing, quantization, evaluation
- **Advanced Compression** — NMCG (74.7% compression), SparseGPT 2:4, Head Pruning, Weight Clustering K=256
- **Mixed-Precision Quantization** — 8-bit attention / 4-bit feed-forward, 6/3-bit variant
- **Evaluation** — chrF++ and BLEU via SacreBLEU, per-language-pair benchmarks
- **GPU Management** — power limits, clock locks, fan control, persistent settings via Task Scheduler
- **Offline Server Setup** — SSH key auth, Python + CUDA Torch installation without internet access
- **Debugging** — 16 common issues with symptom, cause, fix table

## Installation

```bash
# Clone into your Claude Code skills directory
mkdir -p ~/.claude/skills
cp -r working-with-models ~/.claude/skills/
```

Claude Code auto-discovers skills in `~/.claude/skills/`. Restart Claude Code or start a new conversation — the skill activates when you ask about model-related tasks.

## Usage Examples

Once installed, simply ask Claude Code:

- "Download Qwen3-8B from ModelScope and load it in 4-bit"
- "Quantize my model with 8-bit attention and 4-bit FF"
- "My model generates garbage after pruning — what's wrong?"
- "Set up Ollama with a GGUF model for translation"
- "Evaluate chrF++ on my cs-de test set"
- "Lock my GPU to 180W and make it persistent after reboot"

## Requirements

The skill provides guidance. The actual tools must be installed separately:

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
