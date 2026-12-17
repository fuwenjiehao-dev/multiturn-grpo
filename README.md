# Multi-turn GRPO on BFCL

[Technical report (PDF)](output/pdf/multiturn-grpo.pdf) · [Training code](mtgrpo/prefix.py) · [Reproduction notes](docs/engineering.md) · [Data and code sources](docs/provenance.md)

This repository contains the loss and sampling code from two Qwen3-4B training runs on [BFCL Multi-Turn](https://proceedings.mlr.press/v267/patil25a.html). You can run the gradient checks on CPU or inspect the records from all 120 updates with the Python standard library.

## A 5,049-token example

On a request for a stock price, the model said it would look up the company and called a tool. The next prompt included the call and the result, but dropped the sentence. The two sequences happened to have exactly the same length.

![The first prompt and answer have 5,049 tokens, as does the next prompt. The first difference is at position 5,006.](docs/prefix-case.png)

If you train on the last transcript alone, you lose the opening sentence and score the call under a different history. The [trainer](mtgrpo/prefix.py) saves each call’s prompt and sampled answer as token IDs. It shares a forward pass across consecutive calls only as long as the entire earlier sequence remains a prefix.

Run the recount from the project root with Python 3.10 or later.

```sh
python -m mtgrpo.breaks
```

```text
                 Trajectories with a break    Broken boundaries    Equal-length breaks
official         2,760/3,840 (71.88%)          3,535/35,539 (9.95%)      37
fix_credited     2,765/3,840 (72.01%)          3,456/34,969 (9.88%)      27
total            5,525/7,680 (71.94%)          6,991/70,508 (9.92%)      64
```

Each trajectory has several opportunities to break. The command recovers both rates from [per-step histograms](data/prefix_breaks.csv) and runs the chain builder on synthetic IDs with the [four recorded lengths](data/prefix_case.json). The original prompts and answers stay private.

## Gradient checks

Use a fresh Python 3.12 environment without vLLM. After installation the examples run offline. No model download is needed.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
python -m mtgrpo.verify
python -m mtgrpo.boundaries
python -m unittest discover -s tests_training -v
```

[The verifier](mtgrpo/verify.py) runs each call separately through TRL, then compares the loss and gradients with the shared pass. On a randomly initialized one-layer Qwen3, the relative error across all 14 trainable LoRA tensors was 2.52 × 10⁻⁷ in FP32. [A four-layer counterexample](docs/boundaries.md) shows why identical IDs are insufficient when rotary frequencies depend on total sequence length.

## Training and recovery

The CPU example samples two actions per trajectory from a five-token vocabulary and runs the [pilot’s GRPO loss](mtgrpo/core.py). For the first save, pick an unused directory. The last two rows of the resumed run should match steps 2 and 3 of the uninterrupted run, including the adapter hashes.

```sh
python -m mtgrpo.train --steps 3
python -m mtgrpo.train --steps 1 --checkpoint-dir checkpoints/demo
python -m mtgrpo.train --steps 3 --checkpoint-dir checkpoints/demo --resume
python -m mtgrpo.train --steps 2 --reward fix_credited
```

The original [two-GPU setup](docs/engineering.md#one-update-on-two-gpus) used vLLM for sampling and TRL for training. The [publication tests](tests_training/test_publication.py) use an in-memory transport to interrupt the last weight transfer and check that the worker refuses reads. See the [recovery protocol](docs/recovery.md) for the distinction between local checkpoints and the live service.

## Pilot data

One run used the official score. The other withdrew credit for certain state-changing calls when information was missing. Their validation attempt rates differed by +0.97 percentage points (official minus corrected, 95% scenario interval −0.82 to +3.05). The pilot used one training seed and missed the criteria set before training.

```sh
python -m mtgrpo.diagnostics
python -m reward_audit reproduce
python -m reward_audit.context
python -m unittest discover -s tests
```

- [Gradient clipping](docs/diagnostics.md) traces a gradient norm of 7.642 to a step with 64 failures and zero advantages.
- [Reward analysis](docs/methods.md) separates rescoring the same answers from comparing policies after training. Try `python -m reward_audit audit examples/paired.csv --details` on a small file.
- [Scoring examples](docs/scoring.md) and the [interactive example](docs/explorer.html) illustrate the exemptions.

## License

The code is licensed under [Apache-2.0](LICENSE). You may download the data for research and replication and read and cite the report and figures. See [sources and licensing](SCOPE.md) for the full terms.
