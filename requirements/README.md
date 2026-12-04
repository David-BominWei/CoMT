# requirements

Exact freezes installed by `scripts/setup_env.sh` with `--no-deps`; the repo's own packages (`comt`, `sam3`,
`llamafactory`+`comt_sft`, `verl`+`vero_reward`+`comt_rl`, `vlmeval`) are not in the locks and are installed editable
from the checkout.

| lock | python | stages | key versions |
|---|---|---|---|
| `comt.lock` | 3.10 | all: SFT warm-up, teacher, RL, export, evaluation | torch 2.10.0+cu128, transformers 5.20.1, deepspeed 0.19.7, vllm 0.17.0, ray 2.59.0, datasets 5.1.0, numpy 2.2.6, VLMEvalKit's packages; flash-attn 2.8.3.post2 is built by the setup script |

`comt.lock` is `rl.lock` plus the packages of the VLMEvalKit client (its CUDA 13 runtime libraries left out; torch
2.10 brings the CUDA 12.8 ones). It is installed without dependency resolution because vllm 0.17.0 declares
`transformers<5` while the runs used 5.20.1 (as Vero does).

The paper's runs used three environments (8 x RTX A6000, driver 580). Their freezes are kept for a bit-exact
reproduction, see docs/Install.md:

| lock | python | stage | key versions |
|---|---|---|---|
| `sft.lock` | 3.11 | SFT warm-up | torch 2.10.0 (cu128), transformers 4.57.1, deepspeed 0.16.9, peft 0.17.1, datasets 4.0.0, numpy 1.26.4; SDPA attention, no flash-attn |
| `rl.lock` | 3.10 | Vero-I teacher, CoMT RL, eval servers | torch 2.10.0+cu128, transformers 5.20.1, vllm 0.17.0, ray 2.59.0, deepspeed 0.19.7, numpy 2.2.6 |
| `eval.lock` | 3.10 | VLMEvalKit client | torch 2.14.1 (cu130), transformers 5.20.2, datasets 5.1.0 |
