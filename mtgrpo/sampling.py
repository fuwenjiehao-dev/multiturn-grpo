"""Pilot completion checks and BFCL callback, with injectable transport and no server startup."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import math
from types import SimpleNamespace


@dataclass
class SampledCompletion:
    """Original sampler token IDs, including sampled EOS if present."""

    text: str
    prompt_ids: list[int]
    completion_ids: list[int]
    finish_reason: str = "stop"
    behavior_logprobs: list[float] | None = None
    policy_version: int | None = None


def rollout_batch(requests, rollout, workers):
    """Yield (slot, item, ordinal, seed, episode) as independent episodes finish."""
    def run(request):
        slot, item, ordinal, seed = request
        return slot, item, ordinal, seed, rollout(item, seed)

    if workers == 1:
        # Keep in-process HF generation and its process-wide RNG on one thread.
        for request in requests:
            yield run(request)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(run, request) for request in requests}
        try:
            for future in as_completed(jobs):
                jobs.remove(future)
                yield future.result()
        finally:
            for future in jobs:
                future.cancel()


def completion_fields(payload, expected_version, headers, instance):
    if (headers.get("x-bfcl-policy-version") != str(expected_version)
            or headers.get("x-bfcl-instance") != instance):
        raise ValueError("vLLM instance or policy version changed during generation")
    if len(payload["choices"]) != 1:
        raise ValueError("One BFCL decision requires exactly one completion")
    c = payload["choices"][0]
    prompt, tokens = c["prompt_token_ids"], c["token_ids"]
    if not isinstance(prompt, list) or not prompt or not isinstance(tokens, list):
        raise ValueError("Missing server token IDs")
    if any(type(t) is not int or t < 0 for seq in (prompt, tokens) for t in seq):
        raise ValueError("Invalid vLLM token ID")
    usage = payload["usage"]
    if usage["prompt_tokens"] != len(prompt) or usage["completion_tokens"] != len(tokens):
        raise ValueError("vLLM token IDs disagree with usage")
    lp = c["logprobs"]
    probs = lp["token_logprobs"]
    if (lp["tokens"] != [f"token_id:{t}" for t in tokens] or len(probs) != len(tokens)
            or any(type(p) not in (float, int) or not math.isfinite(p) or p > 1e-5 for p in probs)):
        raise ValueError("Behavior logprobs do not match sampled IDs")
    if not isinstance(c["text"], str) or c["finish_reason"] not in {"stop", "length"}:
        raise ValueError("Incomplete vLLM completion")
    return dict(text=c["text"], prompt_ids=prompt, completion_ids=tokens, finish_reason=c["finish_reason"],
                behavior_logprobs=probs, policy_version=expected_version)


class ServerSampler:
    """Inject an OpenAI-compatible client for the original vLLM request path."""

    def __init__(self, client, model, instance, version):
        self.openai, self.model = client, model
        self.instance, self.version = instance, version

    def complete(self, **params):
        expected = self.version
        extra = dict(params.get("extra_body", {}), return_token_ids=True, return_tokens_as_token_ids=True,
                     cache_salt=f"{self.instance}.{expected}")
        request = dict(params, model=self.model, extra_body=extra, logprobs=0,
                       extra_headers={"X-BFCL-Policy-Version": str(expected), "X-BFCL-Instance": self.instance})
        response = self.openai.completions.with_raw_response.create(**request)
        fields = completion_fields(response.parse().model_dump(), expected, response.headers, self.instance)
        return SampledCompletion(**fields)


def recorder(complete, expected_version):
    """Expose the callback from BFCLTrainingEnv.rollout and its per-episode buffer."""
    segments = []

    def create(**params):
        answer = complete(**params)
        if not isinstance(answer, SampledCompletion):
            raise TypeError("Sampler must return a SampledCompletion with the actual token IDs")
        if not answer.prompt_ids or len(answer.completion_ids) > params["max_tokens"]:
            raise ValueError("Sampler returned an empty prompt or exceeded the B2 completion budget")
        segment = dict(prompt=params["prompt"], prompt_ids=list(answer.prompt_ids),
                       completion_ids=list(answer.completion_ids), finish_reason=answer.finish_reason)
        if expected_version is not None or answer.policy_version is not None or answer.behavior_logprobs is not None:
            logs = answer.behavior_logprobs
            if (type(answer.policy_version) is not int or answer.policy_version < 0
                    or expected_version is not None and answer.policy_version != expected_version
                    or segments and answer.policy_version != segments[0].get("policy_version")):
                raise ValueError("Stale or inconsistent sampler policy version")
            if (not isinstance(logs, list) or len(logs) != len(answer.completion_ids)
                    or any(type(v) not in (int, float) or not math.isfinite(v) or v > 0 for v in logs)):
                raise ValueError("One finite sampled-token logprob is required per completion ID")
            segment.update(behavior_logprobs=list(logs), policy_version=answer.policy_version)
        segments.append(segment)
        choice = SimpleNamespace(text=answer.text, finish_reason=answer.finish_reason)
        usage = SimpleNamespace(prompt_tokens=len(answer.prompt_ids), completion_tokens=len(answer.completion_ids))
        return SimpleNamespace(choices=[choice], usage=usage)

    return create, segments
