# Installation

CoMT runs in one Python environment: Python 3.10, torch 2.10.0 (CUDA 12.8), transformers 5.20.1, deepspeed 0.19.7,
vllm 0.17.0, ray 2.59.0, flash-attn 2.8.3 and VLMEvalKit. It serves the SFT warm-up, the RL stages, the checkpoint
export and the evaluation.

## Create the environment

`scripts/setup_env.sh` builds it from an exact freeze (`requirements/comt.lock`). It needs
[uv](https://docs.astral.sh/uv/) and network access to PyPI and download.pytorch.org.

```bash
bash scripts/setup_env.sh comt envs/comt     # builds flash-attn and causal-conv1d against the installed torch (about 1 h)
```

The lock is installed with `--no-deps` (vllm 0.17.0 declares `transformers<5`, but the runs used transformers 5.20.1),
then this checkout's own packages in editable mode: `comt_model` and `depth_anything_v2` (repo root), `sam3`
(`src/experts/sam3`), `llamafactory` + `comt_sft` (`src/train/sft`), `verl` + `vero_reward` + `comt_rl`
(`src/train/rl`) and `vlmeval` (`src/eval/VLMEvalKit`).

Building flash-attn needs a CUDA 12.x toolkit (`CUDA_HOME`). `TORCH_CUDA_ARCH_LIST` picks the GPU architecture
(default 8.6, RTX A6000). `FLASH_ATTN=0` skips the build. Without `uv`, the same steps work with pip:
`pip install --no-deps -r requirements/comt.lock`, then the editable installs above with `--no-deps`.

The paper's runs used NVIDIA RTX A6000 GPUs (48 GB) with driver 580.

## Exact reproduction of the paper's SFT run

The paper's SFT warm-up ran on transformers 4.57.1. To reproduce it bit for bit, build that environment and run the SFT
stage from it:

```bash
bash scripts/setup_env.sh sft envs/sft      # python 3.11, transformers 4.57.1, deepspeed 0.16.9
```

With `train_comt_full.sh`, set `SFT_ENV=envs/sft RL_ENV=envs/comt`. The freezes of the paper's RL and evaluation
environments are kept in `requirements/` as well (`setup_env.sh rl` and `setup_env.sh eval`).

## Download the weights

`scripts/download_weights.sh` downloads the three frozen experts at the Hugging Face revisions the paper's runs used.
It checks the sha256 of every weight file. `BASE=1` also downloads the base model.

```bash
BASE=1 COMT_TEACHERS_DIR=weights bash scripts/download_weights.sh
```

| directory under `COMT_TEACHERS_DIR` | model | revision |
|---|---|---|
| `sam3/sam3.pt` | [facebook/sam3](https://huggingface.co/facebook/sam3) | `3c879f39` |
| `dinov2-with-registers-large/` | [facebook/dinov2-with-registers-large](https://huggingface.co/facebook/dinov2-with-registers-large) | `e4c89a4e` |
| `Depth-Anything-V2-Large/` | [depth-anything/Depth-Anything-V2-Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large) | `cbbb86a3` |
| `Qwen3-VL-4B-Instruct/` (with `BASE=1`) | [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | `ebb281ec` |

`facebook/sam3` is gated. Accept its terms on the Hub and log in (`hf auth login` or `HF_TOKEN`) before downloading.
The launchers read the experts from `COMT_TEACHERS_DIR`. The SFT launcher also takes the base model from there when
`MODEL_PATH` is not set.

Next: [prepare the data](Data.md).
