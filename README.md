<div align="center">

  <img src="assets/logo.svg" alt="CoMT" width="72">

  <h1 style="margin: 0; font-size: 1.8em;">
    Chain-of-Multimodal-Thought: Interleaved Textual and Latent Visual Reasoning
  </h1>

  [![arXiv](https://img.shields.io/badge/arXiv-2612.04778-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.04778)
  [![Project Page](https://img.shields.io/badge/Project_Page-CoMT-e8b10c?style=for-the-badge&logoColor=white)](https://david-bominwei.github.io/CoMT-Project-Page/)
  [![Model](https://img.shields.io/badge/HuggingFace-CoMT--4B-fcd022?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/Deiweiwei/CoMT-4B)
  [![Training Data](https://img.shields.io/badge/HuggingFace-Training_Data-fcd022?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/datasets/Deiweiwei/CoMT-training-data)

</div>

<div align="center">
  <b>
    <a href="https://david-bominwei.github.io/" target="_blank">Bomin Wei</a><sup>1</sup>,
    <a href="https://yujunwei04.github.io/" target="_blank">Junwei Yu</a><sup>4</sup>,
    <a href="https://wakals.github.io/" target="_blank">Yiming Qin</a><sup>2</sup>,
    <a href="https://tech-ai.panasonic.com/en/researcher_introduction/048/" target="_blank">Konstantinos Kallidromitis</a><sup>3</sup>,<br>
    <a href="https://gejiaxin.org/" target="_blank">Jiaxin Ge</a><sup>4</sup>,
    <a href="https://people.eecs.berkeley.edu/~trevor/" target="_blank">Trevor Darrell</a><sup>4</sup>,
    <a href="https://xudongfrankwang.github.io/" target="_blank">XuDong Wang</a><sup>2,4*</sup>
  </b><br>

  <span>
    University of California, Los Angeles<sup>1</sup> &nbsp;
    Duke University<sup>2</sup> &nbsp;
    Panasonic<sup>3</sup> &nbsp;
    University of California, Berkeley<sup>4</sup>
  </span>

  <p>*Corresponding author</p>
</div>

<p align="center">
  <img src="assets/demo.gif" width="100%" alt="CoMT answers a perception question about a teddy bear. Its reasoning mixes text with global, depth and instance visual tokens, and the depth and SAM 3 decoders show what the tokens encode.">
</p>
<p align="center">
  <a href="#-overview">Overview</a> &bull;
  <a href="#-quick-start">Quick Start</a> &bull;
  <a href="docs/Install.md">Installation</a> &bull;
  <a href="docs/Data.md">Data</a> &bull;
  <a href="docs/Train.md">Training</a> &bull;
  <a href="docs/Eval.md">Evaluation</a> &bull;
  <a href="#️-repository-layout">Repository Layout</a> &bull;
  <a href="#-citation">Citation</a>
</p>

## 🔥 News

[2026-12] 🔥 CoMT is released: paper, model, training and evaluation code, and training data.

## 👀 Overview

Text chain-of-thought is good at analytical reasoning, such as math and charts. It loses dense visual information
on perception questions. **CoMT** lets a vision-language model reason in one chain that mixes free-form text with
continuous visual tokens. Global tokens carry scene semantics (DINOv2) and depth (Depth Anything V2). Instance tokens
prompt SAM 3 for an object mask and also carry that object's depth and DINOv2 features. The model decides where in
its reasoning to emit them. Text reasoning stays strong on math and chart questions, and the visual tokens help on
perception questions.

More examples, interactive results and the ablations are on the [project page](https://david-bominwei.github.io/CoMT-Project-Page/).

## 🚀 Quick Start

| | guide |
|---|---|
| **Install the environment** | [docs/Install.md](docs/Install.md) |
| **Download Data** | [docs/Data.md](docs/Data.md) |
| **Train** | [docs/Train.md](docs/Train.md) |
| **Evaluate** | [docs/Eval.md](docs/Eval.md) |

The trained model is on Hugging Face: [Deiweiwei/CoMT-4B](https://huggingface.co/Deiweiwei/CoMT-4B).

## 🗂️ Repository Layout

```
src/
├── model/       comt_model: the 27 added tokens, the grounding heads, the frozen teachers
├── experts/     vendored vision experts: SAM 3 (with our patch), Depth Anything V2, DINOv2 notes
├── train/
│   ├── sft/     stage 1: LLaMA-Factory and our comt_sft package (stage: comt)
│   └── rl/      stage 2: a verl fork (from Vero) and our comt_rl package, hydra configs
└── eval/        VLMEvalKit (vendored), the client, vLLM serve scripts, the scoreboard
scripts/         environment setup, weights and data download, one launcher per stage, the full pipeline
requirements/    exact package versions of the environment (and of the paper's three)
docs/            the guides above
```

Third-party code is vendored at fixed upstream commits, so nothing else needs to be cloned. Each component has a
`VENDORED.md` with its upstream commit and our changes.

## 🪪 License

The code in this repository is released under the Apache License 2.0 ([LICENSE](LICENSE)). Vendored third-party code
keeps its own license, next to it: verl / Vero ([Apache-2.0](src/train/rl/LICENSE)), LLaMA-Factory
([Apache-2.0](src/train/sft/LICENSE)), VLMEvalKit ([Apache-2.0](src/eval/VLMEvalKit/LICENSE)), SAM 3
([SAM License](src/experts/sam3/LICENSE)) and Depth Anything V2 ([Apache-2.0](src/experts/depth_anything_v2/LICENSE)
for the code).

The weights that `scripts/download_weights.sh` fetches are not part of this repository and come with their own terms:
Qwen3-VL-4B-Instruct (Apache-2.0), SAM 3 (SAM License, gated), DINOv2 with registers (Apache-2.0) and Depth Anything V2
Large (CC-BY-NC-4.0, non-commercial).

## 📮 Contact

For questions about the code, please open an issue in this repository. Your question may help someone else too.

## 📝 Citation

If you use CoMT in your research, please cite:

```bibtex
@article{wei2026comt,
  title   = {Chain-of-Multimodal-Thought: Interleaved Textual and Latent Visual Reasoning},
  author  = {Wei, Bomin and Yu, Junwei and Qin, Yiming and Kallidromitis, Konstantinos
             and Ge, Jiaxin and Darrell, Trevor and Wang, XuDong},
  journal = {arXiv preprint arXiv:2612.04778},
  year    = {2026}
}
```
