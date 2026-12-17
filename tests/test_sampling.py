"""Replay the original vLLM request and BFCL response callback without a service."""
import unittest
from unittest.mock import Mock

from mtgrpo.sampling import ServerSampler, recorder, rollout_batch


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.send = self.client.completions.with_raw_response.create
        self.response = self.send.return_value
        self.response.headers = {"x-bfcl-policy-version": "2", "x-bfcl-instance": "pilot"}
        self.choice = dict(text="write", finish_reason="stop", prompt_token_ids=[2, 4], token_ids=[3, 1],
                           logprobs=dict(tokens=["token_id:3", "token_id:1"], token_logprobs=[-.2, -.4]))
        self.response.parse.return_value.model_dump.return_value = dict(
            choices=[self.choice], usage={"prompt_tokens": 2, "completion_tokens": 2})
        self.sampler = ServerSampler(self.client, "policy", "pilot", 2)
        self.create, self.segments = recorder(self.sampler.complete, 2)

    def test_request_and_original_token_ids_including_stop(self):
        result = self.create(prompt="first turn", max_tokens=2, extra_body=dict(top_k=20))
        self.assertEqual(result.choices[0].text, "write")
        request = self.send.call_args.kwargs
        self.assertEqual(request["extra_headers"]["X-BFCL-Policy-Version"], "2")
        self.assertEqual(request["extra_body"], dict(top_k=20, cache_salt="pilot.2",
                                                      return_token_ids=True, return_tokens_as_token_ids=True))
        self.assertEqual(self.segments[0]["completion_ids"], [3, 1])
        self.assertEqual(self.segments[0]["behavior_logprobs"], [-.2, -.4])
        self.assertEqual(self.segments[0]["policy_version"], 2)
        # A consistent new server reply can still be wrong for this open trajectory.
        self.sampler.version = 3
        self.response.headers["x-bfcl-policy-version"] = "3"
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.create(prompt="second turn", max_tokens=2)
        self.assertEqual(len(self.segments), 1)

    def test_reject_stale_service_and_misaligned_tokens(self):
        for key, bad in (("x-bfcl-instance", "restarted"), ("x-bfcl-policy-version", "1")):
            original = self.response.headers[key]
            self.response.headers[key] = bad
            with self.assertRaisesRegex(ValueError, "instance or policy"):
                self.create(prompt="test", max_tokens=2)
            self.response.headers[key] = original
        self.choice["logprobs"]["tokens"].reverse()
        with self.assertRaisesRegex(ValueError, "logprobs"):
            self.create(prompt="test", max_tokens=2)
        self.assertFalse(self.segments)

    def test_reject_excess_budget_and_nonfinite_scores(self):
        with self.assertRaisesRegex(ValueError, "budget"):
            self.create(prompt="test", max_tokens=1)
        self.choice["logprobs"]["token_logprobs"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "logprobs"):
            self.create(prompt="test", max_tokens=2)
        self.assertFalse(self.segments)

    def test_concurrency_retains_request_identity(self):
        requests = [(slot, str(slot // 8), slot % 8, 10 + slot) for slot in range(64)]
        for workers in (1, 4):
            rows = rollout_batch(requests, lambda item, seed: (item, seed), workers)
            self.assertEqual(sorted(rows), [(*r, (r[1], r[3])) for r in requests])
