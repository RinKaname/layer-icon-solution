# AGENTS.md — RinKaname/layer-icon-solution

> Migrated from Google Jules memories for Google Antigravity.

## Workflow & Preferences

- Before making code changes, enter deep planning mode: ask clarifying questions to confirm assumptions and requirements (avoiding questions whose answers can be derived directly from the codebase). Create an execution plan only after requirements are clear; once approved, execute autonomously without asking for further confirmation unless blocked.

## Build, Run & Test

- The Python development environment for the pipeline requires the following core dependencies: torch, torchvision, transformers, pandas, Pillow, numpy, tqdm, sentencepiece, and protobuf.

## Architecture & Project Notes

- The repository is a Kaggle starter pipeline for the 'Layered Icon Stack Reconstruction' challenge. It uses a PyTorch-based multimodal vision-language architecture (e.g., SigLIP-large) with a Transformer Decoder for candidate self-attention and z-depth ordering, and uses weighted BCE loss with residual connections and learning rate warmup for training stability.
- The Kaggle evaluation environment for this repository uses an NVIDIA A10G GPU with a 90-minute execution time limit. All training and inference computations in solution.py must be optimized to fit within this constraint.
- The project's entry point for evaluation is solution.py, which must be formatted to accept the public dataset directory path as sys.argv[1] and the expected submission output path as sys.argv[2].
