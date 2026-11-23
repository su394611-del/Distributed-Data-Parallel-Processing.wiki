# Distributed LLM Training with PyTorch DDP — Wiki

Welcome to the documentation for a **runnable data-parallel training demonstration** using PyTorch. The project has two clearly separated modes: **a small causal Transformer built from scratch**and adapter-based fine-tuning of a pretrained Qwen2.5-0.5B-Instruct model.

> **Scope:** This code implements **DistributedDataParallel (DDP)** for model training. DDP replicates the model in every worker and averages gradients. The tiny model is not a frontier-scale LLM. GPU/Qwen runs require separate validation on compatible CUDA hardware.

## Start here

- **Design:** [[System-Architecture]], [[Low-Level-Design]], [[DDP-Gradient-Synchronization]]
- **Model internals:** [[Tiny-Transformer]], [[Qwen-LoRA]]
- **Operate:** [[Installation]], [[Quick-Start]], [[Configuration]], [[Jupyter-and-Colab]]
- **Understand behavior:** [[Data-Pipeline]], [[Runtime-Sequence]], [[Checkpoints]], [[GPU-and-Distributed-Backends]]
- **Quality:** [[Testing]], [[Security-and-Limitations]], [[Troubleshooting]], [[Future-Enhancements]]

## What is inside?

| File | Role |
| --- | --- |
| `llm_ddp_parallel_training.py` | Training CLI: tiny causal Transformer or Qwen LoRA |
| `LLM_DDP_Parallel_Training.ipynb` | Notebook that writes and launches the training script |
| `requirements.txt` | Python dependencies |
| `README.md` | Original project README |
| `diagrams/*.mmd` | Standalone editable Mermaid sources, in the code repository |
| [Wiki repository](https://github.com/su394611-del/Distributed-Data-Parallel-Processing.wiki.git) | Published Wiki Markdown |

## Basic flow

```text
text corpus → IndexedTextDataset → DistributedSampler (per rank)
→ collator → replicated model → forward loss → backward + gradient AllReduce
→ optimizer update → rank-0 checkpoint / LoRA adapters
```

## Validation performed for this package

Tiny mode executed successfully with one CPU worker and two CPU DDP workers, each for two steps. Each run wrote a checkpoint. Qwen LoRA, CUDA and multi-GPU performance have **not** been tested.

See [[Publishing-the-Wiki]] for the separate GitHub code repository and Wiki publication process.
