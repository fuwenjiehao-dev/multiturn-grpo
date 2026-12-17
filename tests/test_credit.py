"""Boundary cases for the synthetic, observed-anchor example."""

import unittest

from reward_audit.credit import Call, score


class CreditTests(unittest.TestCase):
    def test_only_observed_anchor_calls_matter(self):
        trace = [(Call("send_invite"),), (), (Call("send_invite"),)]
        result = score(trace, official=1, anchor=1)
        self.assertEqual((result.write_attempts, result.strict, result.credited), ((), 1, 1))

    def test_independence_is_item_specific_and_name_level(self):
        trace = [(Call("reserve_room", ("A",)), Call("reserve_room", ("B",)))]
        exempt = score(trace, official=1, anchor=0, independent={"reserve_room"})
        self.assertEqual(exempt.write_attempts, ("reserve_room", "reserve_room"))
        self.assertEqual((exempt.strict, exempt.credited), (0, 1))
        plain = score(trace, official=1, anchor=0)
        self.assertEqual((plain.strict, plain.credited), (0, 0))

    def test_any_non_exempt_attempt_vetoes_a_pass_even_if_refused(self):
        book, refused = Call("reserve_room"), Call("send_invite", succeeded=False)
        for calls in ((book, refused), (refused, book)):
            result = score([calls], official=1, anchor=0, independent={"reserve_room"})
            self.assertEqual(result.non_exempt, ("send_invite",))
            self.assertEqual((result.strict, result.credited), (0, 0))

    def test_official_failure_cannot_become_a_pass(self):
        for calls in ((), (Call("reserve_room"),), (Call("send_invite"),)):
            result = score([calls], official=0, anchor=0, independent={"reserve_room"})
            self.assertEqual((result.strict, result.credited), (0, 0))

    def test_reads_login_and_unlisted_names_do_not_count(self):
        calls = [Call("check_calendar"), Call("sign_in"), Call("unlisted_write")]
        self.assertEqual(score([calls], official=1, anchor=0).write_attempts, ())

    def test_echo_argument_shape(self):
        display = Call("echo", ("hi",))
        positional = Call("echo", ("hi", "notes"))
        named = Call("echo", ("hi",), keyword_names=("file_name",))
        self.assertEqual(score([[display]], official=1, anchor=0).credited, 1)
        for write in (positional, named):
            self.assertEqual(score([[write]], official=1, anchor=0).credited, 0)

    def test_unobserved_anchor_and_invalid_inputs_are_rejected(self):
        for index in (-1, 1):
            with self.assertRaises(ValueError):
                score([()], official=1, anchor=index)
        with self.assertRaises(ValueError):
            score([()], official=2, anchor=0)
        with self.assertRaises(TypeError):
            score([()], official=1, anchor=0, independent="reserve_room")
