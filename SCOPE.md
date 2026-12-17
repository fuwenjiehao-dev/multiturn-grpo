# Sources and licensing

## Scope of the code license

The [Apache License, Version 2.0](LICENSE) (`Apache-2.0`) covers the project's original software. This includes the Python source in `mtgrpo/`, `reward_audit/`, `tools/`, `tests/` and `tests_training/`, the [standalone demo](docs/explorer.html) (HTML, CSS and JavaScript), configuration files and code examples in the documentation. See [source provenance](docs/provenance.md) for the origins of the training code and CPU examples.

## Data, report and figures

The following materials have separate permissions.

| Material | Permitted use |
|---|---|
| `data/`, `evidence/` and `examples/` | You may download, store, copy and analyze these files for research and replication, including making local working copies and transforming the data to verify the results. |
| [Technical report](output/pdf/multiturn-grpo.pdf), documentation text and figures | You may download copies for reading, link to these materials and cite them. |

The rights holders reserve all other rights in these materials. These permissions do not grant a general right to redistribute the files or publish adaptations. They do not limit rights under applicable law or the hosting platform's terms, including viewing and forking a public repository on GitHub. Third-party materials, fonts and dependencies retain their own licenses.

The data include group and scenario counts, step summaries and per-chain diagnostics for four clipped updates. Item aliases can link records across runs. Some individual pass/fail outcomes can be inferred. The release omits raw prompts and answers, sampled token IDs, original task identifiers and model weights.

## Upstream work

- The pilot used a local training and validation split of [BFCL Multi-Turn](https://proceedings.mlr.press/v267/patil25a.html) from [bfcl-eval 2025.12.17](https://pypi.org/project/bfcl-eval/2025.12.17/). [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) was the historical base model.
- The scoring annotations came from Yangze Liu and Zhongyi Han's [Asking Earns Nothing](https://github.com/YangzeLiu/asking-earns-nothing#license). Their [NOTICE](https://github.com/YangzeLiu/asking-earns-nothing/blob/7f20cf1bdc37fc8d3954ef8488b80ef8bf8c9c02/NOTICE) credits UC Berkeley's Gorilla project and identifies bfcl-eval 2026.3.23 as the source of the items used to construct the pairs. BFCL and Asking Earns Nothing use Apache-2.0.
- [TRL](https://github.com/huggingface/trl), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft) and [PyTorch](https://pytorch.org/) run the local training exercise. The loss adapter depends on TRL 0.29.1 internals. The original sampler used [vLLM](https://github.com/vllm-project/vllm).
- [GRPO](https://arxiv.org/abs/2402.03300), the [attempt indicator](https://arxiv.org/abs/2610.04429) and [related work on group-relative credit](https://arxiv.org/abs/2610.35716) inform the study. See the [measurement definitions](docs/methods.md).
