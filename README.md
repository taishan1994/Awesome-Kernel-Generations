# Awesome-Kernel-Generations

LLM 生成与优化 GPU Kernel 的调研索引，重点关注 CUDA、Triton、KernelBench 以及面向真实硬件执行反馈的 Agent/RL 方法。

## 相关综述

- [Awesome-LLM4Kernel](https://github.com/kcxain/Awesome-LLM4Kernel)
- [Awesome LLM-Driven Kernel Generation](https://github.com/flagos-ai/awesome-LLM-driven-kernel-generation)

## 数据集

| 数据集 | 地址 | 规模 | 说明 |
| --- | --- | ---: | --- |
| AI CUDA Engineer Archive | [Hugging Face](https://huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive) | 30k | 基于 KernelBench 的 CUDA 生成、执行、profiling 与错误轨迹。 |
| CUDA-Agent-Ops-6K | [Hugging Face](https://huggingface.co/datasets/BytedTsinghua-SIA/CUDA-Agent-Ops-6K) | 6k | 面向 Agentic RL 的可执行 CUDA 算子级训练任务。 |
| CUDA-LLM | [Hugging Face](https://huggingface.co/datasets/ByteDance-Seed/cudaLLM-data) | 未说明 | PyTorch 参考实现与优化 CUDA kernel 的配对数据。 |
| drkernel-coldstart-8k | [Hugging Face](https://huggingface.co/datasets/hkust-nlp/drkernel-coldstart-8k) | 8.9k | DR. KERNEL 冷启动 SFT 的多轮轨迹。 |
| drkernel-rl-data | [Hugging Face](https://huggingface.co/datasets/hkust-nlp/drkernel-rl-data) | 71k | DR. KERNEL 在线 RL 的 query pool。 |

## 论文与项目

论文正文、最新补充和代码仓库 Star 快照见 [论文.md](论文.md)。

## Benchmark

- [KernelBench](https://github.com/tongzhou80/KernelBench)：PyTorch → CUDA/DSL 的正确性与性能评测，包含 Level 1–4。
- [TritonBench](https://github.com/thunlp/TritonBench)：Triton 算子生成与优化评测。
- [ComputeEval](https://github.com/NVIDIA/compute-eval)：NVIDIA CUDA 代码生成评测。

## 维护说明

- Star 数是 GitHub 页面在 2026-12-09 的快照，会随时间变化。
- “无公开代码”表示截至该快照未找到论文作者维护的公开 GitHub 仓库；不代表论文不可复现。
