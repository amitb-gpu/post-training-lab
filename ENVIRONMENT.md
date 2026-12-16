# Environment

Recorded on 2026-12-16. Conda env `post-training-lab`.

## GPU smoke test (`python scripts/smoke_gpu.py`)

```
python 3.12.16 | torch 2.14.1+cu130 | cuda 13.0
gpu NVIDIA GeForce RTX 5090 | 31.8 GiB | sm_120
GPU smoke test: PASS
```

## Host

- WSL2 kernel 6.18.33.2-microsoft-standard-WSL2, Ubuntu 26.04.1 LTS
- NVIDIA driver 621.01

## Key packages

```
accelerate                    1.15.0
datasets                      5.1.0
huggingface_hub               2.3.0
jsonschema                    4.26.0
numpy                         2.5.2
peft                          0.21.2
pytest                        9.2.0
safetensors                   0.8.0
tokenizers                    0.23.3
torch                         2.14.1+cu130
transformers                  5.21.0
trl                           1.20.0
```
