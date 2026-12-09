# Awesome-Kernel-Generations

LLM生成kernnel调研。目前已有一些使用LLM生成Kernels的综述：

将LLM4kernels分为四大类：

- Search-based piplines
- Agent-based pipelines
- Domain-specific Models
- Agentic RL

[flagosai/awesome-LLM-driven-kernel-generation]( https://github.com/flagosai/awesome-LLM-driven-kernel-generation)

![image-20260313170255343](assets/image-20260313170255343.png)

目前正好也在调研LLM生成Kernels的相关工作，做一些补充。

# 数据集

这里关注的是cuda-kernels数据的生成。

|                                                              | 路径                                                         | 数量   | 说明                                                         |
| ------------------------------------------------------------ | ------------------------------------------------------------ | ------ | ------------------------------------------------------------ |
| [AI CUDA Engineer 数据集 ](https://sakana.ai/ai-cuda-engineer/) | https://huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive | 30k    | 我们发布了 [AI CUDA Engineer 数据集 ](https://sakana.ai/ai-cuda-engineer/)，其中包含由 [AI CUDA Engineer](https://pub.sakana.ai/ai-cuda-engineer/paper) 生成的约 30,000 个 CUDA 内核。该数据集以 CC-By-4.0 许可发布，可通过 HuggingFace 访问，并[在此处](https://pub.sakana.ai/ai-cuda-engineer)进行交互式可视化。该数据集基于 [KernelBench](https://scalingintelligence.stanford.edu/KernelBenchLeaderboard/) 中提供的内核任务，包含 torch 参考实现、torch、NCU 和 Clang-tidy 的性能分析数据、每个任务的多个内核、错误信息以及相对于 torch 原生运行时和编译运行时的加速比得分。 |
| CUDA-Agent-Ops-6K                                            | https://huggingface.co/datasets/BytedTsinghua-SIA/CUDA-Agent-Ops-6K | 6k     | CUDA-Agent-Ops-6K 包含 6000 个合成的算子级训练任务， 专为大规模智能体强化学习训练而设计。其目的是提供多样化且可执行的面向 CUDA 的训练任务，并降低 KernelBench 评估的污染风险。 |
| CUDA-LLM                                                     | https://huggingface.co/datasets/ByteDance-Seed/cudaLLM-data  | 未说明 | 这是一个高质量的 PyTorch 算子测试用例数据集，旨在对 LLM 生成优化 CUDA 内核的能力进行基准测试和评估。数据集提供配对的 PyTorch 问题和自定义 CUDA 优化解。 |
| hkust-nlp/drkernel-coldstart-8k                              | https://huggingface.co/datasets/hkust-nlp/drkernel-coldstart-8k | 8.9k   | DR.Kernel 冷启动 SFT 多轮轨迹。 |
| hkust-nlp/drkernel-rl-data                                   | https://huggingface.co/datasets/hkust-nlp/drkernel-rl-data   | 71k    | DR.Kernel 在线 RL query pool。 |
| [kernelbench.com 审计轨迹数据集](https://kernelbench.com) | https://huggingface.co/datasets/Infatoshi/kernelbench-cuda-traces | 1.07k  | 独立维护的 Agentic GPU Kernel 优化基准与公开证据库，含源码、Roofline 数据及 agent 轨迹。 |

# 论文

论文清单与补充调研见[论文.md](论文.md)，包含论文摘要、发表信息、代码链接及 Star 快照。

# 评估Benchmark

## KernelBench & TritonBench

[KernelBench](https://github.com/ScalingIntelligence/KernelBench) 及 [TritonBench](https://github.com/thunlp/TritonBench) 是常见的 kernel 生成与优化评估基准。

# 其余资源

[Awesome-LLM4Kernel](https://github.com/kcxain/Awesome-LLM4Kernel)

[Awesome LLM-Driven Kernel Generation](https://github.com/flagos-ai/awesome-LLM-driven-kernel-generation)
