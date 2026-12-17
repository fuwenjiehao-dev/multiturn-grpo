"""Trajectory weights and the TRL 0.29.1 loss adapter.

Extracted from grpo.py in the training snapshot. See docs/provenance.md.
"""

import math


def plans(episodes, reward):
    """Normalize across k complete episodes, then distribute each episode's weight."""
    if len(episodes) < 2 or len({x["id"] for x in episodes}) != 1:
        raise ValueError("GRPO requires at least two trajectories of the same item")
    key = {"official": "r_official", "fix_attempt": "r_fix_a", "fix_credited": "r_fix_credited"}[reward]
    rewards = [e[key] for e in episodes]
    if any(r not in (0, 1) for r in rewards):
        raise ValueError("Selected reward is undefined; resolve anchor handling first")
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean)**2 for r in rewards) / (len(rewards) - 1))
    segments = []
    for e, r in zip(episodes, rewards):
        total = sum(len(s["completion_ids"]) for s in e["segments"])
        if total != e["generated_tokens"]:
            raise ValueError("Sampled token ledger disagrees with the trajectory")
        for s in e["segments"]:
            n = len(s["completion_ids"])
            if n:
                segments.append((s, (r - mean) / (std + 1e-4), n / total / len(episodes)))
    return segments, mean, std


def correction_ratio(old, behavior, mode, cap):
    """TRL 0.29.1 capped importance correction for this rendered assistant decision."""
    if mode != "token_truncate" or cap != 3:
        raise ValueError("BFCL uses token_truncate with cap=3 in both arms")
    if behavior.shape != old.shape:
        raise ValueError("Sampled logprob shape differs from policy logprobs")
    delta = old.detach().float() - behavior.float()
    return delta.clamp(max=math.log(cap)).exp()


IS_RATIO_EDGES = (.25, .5, .75, 1., 1.25, 1.5, 2., 3., 5., 10.)


def is_counts(segments, cap, device):
    """Return additive counts for one rank. Each tensor is one real decision's generated tokens."""
    import torch

    log_ratios = torch.cat(segments) if segments else torch.empty(0, device=device)
    ratios = log_ratios.exp()  # deliberately uncapped; overflows enter the final bin
    edges = ratios.new_tensor(IS_RATIO_EDGES)
    bins = torch.bincount(torch.bucketize(ratios, edges, right=False), minlength=len(edges) + 1)
    # TRL v0.29.1 sequence_mask exponentiates the SUM of token log-ratios, then uses strict > cap.
    seq_logs = torch.stack([s.sum() for s in segments]) if segments else log_ratios
    extra = torch.stack(((~log_ratios.isfinite()).sum(), (ratios > cap).sum(),
                         bins.new_tensor(len(segments)), (seq_logs.exp() > cap).sum()))
    return torch.cat((bins, extra))


def is_summary(counts, cap, expected_tokens):
    bins = counts[:-4]
    invalid, clipped, segments, masked = counts[-4:]
    tokens = sum(bins)
    if invalid or tokens != expected_tokens or not tokens or not segments:
        raise ValueError("Importance sampling diagnostics disagree with the real generated-token ledger")
    return dict(cap=cap, token_count=tokens, tokens_above_cap=clipped, token_truncated_fraction=clipped/tokens,
                segment_count=segments, sequence_masked_segments=masked, sequence_masked_fraction=masked/segments,
                uncapped_token_ratio_histogram=dict(upper_edges_inclusive=list(IS_RATIO_EDGES), counts=bins))


def bfcl_trainer_class():
    from trl import GRPOTrainer

    class BFCLTrainer(GRPOTrainer):
        """Retain current-policy log probabilities for trajectory-weighted KL logging."""

        def decision_loss(self, model, inputs, *, precomputed=None):
            self.segment_inputs = inputs
            self.segment_forward = precomputed
            try:
                return self._compute_loss(model, inputs)
            finally:
                self.segment_inputs = None
                self.segment_forward = None

        def _get_per_token_logps_and_entropies(self, *args, **kwargs):
            result = getattr(self, "segment_forward", None)
            if result is None:
                result = super()._get_per_token_logps_and_entropies(*args, **kwargs)
            if kwargs.get("compute_entropy"):
                self.decision_logps = result[0].detach()
                if self.use_vllm:
                    # Exactly one optimizer update follows all decisions. The
                    # pre-update policy is also the old policy for this rollout.
                    data = self.segment_inputs
                    data["old_per_token_logps"] = self.decision_logps
                    data["importance_sampling_ratio"] = correction_ratio(
                        self.decision_logps, data["sampling_per_token_logps"],
                        self.vllm_importance_sampling_mode, self.vllm_importance_sampling_cap,
                    )
            return result

    return BFCLTrainer
