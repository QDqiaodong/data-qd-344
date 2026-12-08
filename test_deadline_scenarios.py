"""Scenario tests for deadline-slot incremental batch scheduling."""
import time
import tracemalloc
import unittest

from decode_batch import (BigramModel, CapacityExceeded, DeadlineInfeasible,
                          Decoder, Result, MAX_DEADLINE_SLOT)


def cycle_model():
    # seed -> reply -> end; repeat -> repeat (permanent cycle).
    return BigramModel(('seed', 'reply', 'repeat', 'end'),
                       ((0, 3, 0, 0), (0, 0, 0, 3), (0, 0, 3, 0), (0, 0, 0, 3)),
                       'end')


class JointAdmissionTests(unittest.TestCase):
    def setUp(self):
        # repeat -> repeat: actual work equals the token limit.
        self.model = cycle_model()

    def test_two_slot_deadlines_reject_three_work_request(self):
        decoder = Decoder(self.model, capacity=8, batch_size=2)
        decoder.submit('d1', ['repeat'], 2, deadline_slot=2)
        decoder.submit('d2', ['repeat'], 2, deadline_slot=2)
        with self.assertRaises(DeadlineInfeasible):
            decoder.submit('d3', ['repeat'], 3, deadline_slot=4)
        # Rejection leaves queue, occupancy and next_slot untouched.
        self.assertEqual(decoder.next_slot, 0)
        self.assertEqual(decoder.step(),
                         (Result('d1', 'repeat'), Result('d2', 'repeat')))
        self.assertEqual(decoder.step(),
                         (Result('d1', 'repeat', 'limit'),
                          Result('d2', 'repeat', 'limit')))

    def test_four_request_mix_all_admitted_and_ordered(self):
        decoder = Decoder(self.model, capacity=8, batch_size=2)
        decoder.submit('ord', ['seed'], 5)                 # ordinary
        decoder.submit('s1', ['repeat'], 1, deadline_slot=2)
        decoder.submit('s2', ['repeat'], 1, deadline_slot=2)
        decoder.submit('long', ['repeat'], 3, deadline_slot=3)
        # First batch: earliest short deadline stream + the long stream.
        first = decoder.step()
        self.assertEqual(first, (Result('s1', 'repeat', 'limit'),
                                 Result('long', 'repeat')))
        second = decoder.step()
        self.assertEqual(second, (Result('s2', 'repeat', 'limit'),
                                  Result('long', 'repeat')))
        # Slot 2: ordinary stream is ahead of the rotated long stream.
        third = decoder.step()
        self.assertEqual(third, (Result('ord', 'reply'),
                                 Result('long', 'repeat', 'limit')))
        # The ordinary stream already emitted one reply in slot 2; its final
        # EOS inference drains next and releases the slot immediately.
        results = []
        while True:
            batch = decoder.step()
            if not batch:
                break
            results.extend(batch)
        self.assertEqual(results, [Result('ord', '', 'end')])

    def test_long_work_two_changes_first_batch_composition(self):
        decoder = Decoder(self.model, capacity=8, batch_size=2)
        decoder.submit('ord', ['seed'], 5)
        decoder.submit('s1', ['repeat'], 1, deadline_slot=2)
        decoder.submit('s2', ['repeat'], 1, deadline_slot=2)
        decoder.submit('long', ['repeat'], 2, deadline_slot=3)
        first = decoder.step()
        self.assertEqual(first, (Result('ord', 'reply'),
                                 Result('s1', 'repeat', 'limit')))
        # Everything still finishes on time.
        finished = {row.request_id for row in first if row.finish}
        for _ in range(6):
            for row in decoder.step():
                if row.finish:
                    finished.add(row.request_id)
        self.assertEqual(finished, {'ord', 's1', 's2', 'long'})


class EosDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.model = cycle_model()

    def test_deadline_one_rejected_even_with_huge_limit(self):
        decoder = Decoder(self.model, capacity=4, batch_size=2)
        with self.assertRaises(DeadlineInfeasible):
            decoder.submit('x', ['seed'], 10 ** 9, deadline_slot=1)
        self.assertEqual(decoder.next_slot, 0)
        self.assertEqual(decoder.step(), ())

    def test_deadline_two_admits_and_frees_slot_at_first_slot(self):
        decoder = Decoder(self.model, capacity=1, batch_size=1)
        decoder.submit('x', ['seed'], 10 ** 9, deadline_slot=2)
        self.assertEqual(decoder.next_slot, 0)
        # Slot 0: reply emitted; slot 1: EOS inference emits the empty-token
        # end event and releases the occupancy immediately.
        self.assertEqual(decoder.step(), (Result('x', 'reply'),))
        self.assertEqual(decoder.next_slot, 1)
        self.assertEqual(decoder.step(), (Result('x', '', 'end'),))
        # Slot freed: the same ID can be reused right away.  The new request
        # needs two inferences (reply, then EOS) starting at slot 2, so its
        # deadline must be strictly after slot 3.
        decoder.submit('x', ['seed'], 2, deadline_slot=5)
        self.assertEqual(decoder.step(), (Result('x', 'reply'),))
        self.assertEqual(decoder.next_slot, 3)
        self.assertEqual(decoder.step(), (Result('x', '', 'end'),))


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.model = cycle_model()

    def test_deadline_range_and_bool_rejection(self):
        decoder = Decoder(self.model, capacity=2, batch_size=1)
        for bad in (-1, 10 ** 9 + 1, True, False):
            with self.assertRaises(ValueError):
                decoder.submit('x', ['seed'], 2, deadline_slot=bad)
        # Boundary values are accepted (0 fails on feasibility, 10**9 works).
        with self.assertRaises(DeadlineInfeasible):
            decoder.submit('x', ['seed'], 2, deadline_slot=0)
        decoder.submit('y', ['repeat'], 1, deadline_slot=10 ** 9)

    def test_capacity_and_vocab_envelope(self):
        # 257-token vocabulary (256 regular tokens + end) is over the envelope.
        big_tokens = tuple(f't{i}' for i in range(256)) + ('end',)
        scores = tuple(tuple(0 for _ in big_tokens) for _ in big_tokens)
        big_model = BigramModel(big_tokens, scores, 'end')
        decoder = Decoder(big_model, capacity=64, batch_size=8)
        with self.assertRaisesRegex(ValueError, 'vocabulary'):
            decoder.submit('x', ['t0'], 1, deadline_slot=5)
        decoder2 = Decoder(self.model, capacity=65, batch_size=8)
        with self.assertRaisesRegex(ValueError, 'capacity'):
            decoder2.submit('x', ['seed'], 1, deadline_slot=5)
        # Exactly at the envelope (256 tokens incl. end, capacity 64) works.
        ok_tokens = tuple(f't{i}' for i in range(255)) + ('end',)
        ok_scores = tuple(tuple(0 for _ in ok_tokens) for _ in ok_tokens)
        ok_model = BigramModel(ok_tokens, ok_scores, 'end')
        decoder3 = Decoder(ok_model, capacity=64, batch_size=8)
        decoder3.submit('x', ['t0'], 1, deadline_slot=2)  # tie -> t0 -> end

    def test_capacity_exceeded_contract_kept(self):
        decoder = Decoder(self.model, capacity=2, batch_size=1)
        decoder.submit('a', ['seed'], 2)
        decoder.submit('b', ['seed'], 2)
        with self.assertRaises(CapacityExceeded):
            decoder.submit('c', ['seed'], 2)
        with self.assertRaises(CapacityExceeded):
            decoder.submit('c', ['seed'], 2, deadline_slot=5)

    def test_infeasible_admission_changes_nothing(self):
        decoder = Decoder(self.model, capacity=4, batch_size=1)
        decoder.submit('a', ['repeat'], 2, deadline_slot=2)
        with self.assertRaises(DeadlineInfeasible):
            decoder.submit('b', ['repeat'], 4, deadline_slot=4)
        self.assertEqual(decoder.next_slot, 0)
        self.assertEqual(len(decoder._active), 1)
        self.assertEqual(decoder.step(), (Result('a', 'repeat'),))

    def test_empty_step_advances_slot(self):
        decoder = Decoder(self.model, capacity=2, batch_size=2)
        self.assertEqual(decoder.next_slot, 0)
        self.assertEqual(decoder.step(), ())
        self.assertEqual(decoder.next_slot, 1)
        decoder.submit('a', ['repeat'], 1, deadline_slot=3)
        # Two empty slots already passed: only slots 1 and 2 remain, work 1
        # with deadline 3 is still feasible (slot 2 < 3).
        self.assertEqual(decoder.step(), (Result('a', 'repeat', 'limit'),))

    def test_next_slot_is_read_only(self):
        decoder = Decoder(self.model, capacity=2, batch_size=2)
        with self.assertRaises(AttributeError):
            decoder.next_slot = 5

    def test_eos_inference_counts_as_work_and_uses_tie_rule(self):
        # All-zero scores: token-order tie picks the first token, which from
        # 'seed' is 'reply'; reply then ties toward 'seed' before 'end'.
        tokens = ('seed', 'reply', 'end')
        scores = ((0, 0, 0), (0, 0, 0), (0, 0, 0))
        tie_model = BigramModel(tokens, scores, 'end')
        decoder = Decoder(tie_model, capacity=2, batch_size=1)
        # seed -> reply (tie, first), reply -> seed (tie, first): a cycle, so
        # the token limit governs and deadline 1 cannot fit even one inference.
        with self.assertRaises(DeadlineInfeasible):
            decoder.submit('c', ['seed'], 3, deadline_slot=1)

    def test_rejected_admission_preserves_queue_order(self):
        decoder = Decoder(self.model, capacity=4, batch_size=1)
        decoder.submit('a', ['repeat'], 1, deadline_slot=2)
        decoder.submit('b', ['repeat'], 1, deadline_slot=3)
        before = [r.request_id for r in decoder._queue]
        with self.assertRaises(DeadlineInfeasible):
            decoder.submit('c', ['repeat'], 5, deadline_slot=3)
        self.assertEqual([r.request_id for r in decoder._queue], before)
        self.assertEqual(decoder.next_slot, 0)
        self.assertEqual(len(decoder._active), 2)

    def test_ordinary_streams_need_no_future_reservation(self):
        # Ordinary streams only occupy in-flight seats; a deadline request is
        # admitted as long as the deadline-only schedule stays feasible.
        decoder = Decoder(self.model, capacity=4, batch_size=1)
        decoder.submit('ord1', ['seed'], 8)
        decoder.submit('ord2', ['seed'], 8)
        # One deadline stream, work 2, batch size 1: it needs two slots, and the
        # ordinary streams merely queue behind it without breaking the promise.
        decoder.submit('d', ['repeat'], 2, deadline_slot=4)
        finished = {}
        for _ in range(20):
            cur = decoder.next_slot
            for row in decoder.step():
                if row.finish:
                    finished[row.request_id] = cur
            if not decoder._active:
                break
        self.assertLess(finished['d'], 4)


class LongHorizonTests(unittest.TestCase):
    def test_billion_slot_plan_budget(self):
        model = cycle_model()
        decoder = Decoder(model, capacity=64, batch_size=8)
        # Build the model first; measure only decoder construction onward.
        tracemalloc.start()
        start = time.perf_counter()
        for i in range(7):
            decoder.submit(f'L{i}', ['repeat'], 10 ** 9, deadline_slot=10 ** 9)
        decoder.submit('M', ['repeat'], 10 ** 9 - 1, deadline_slot=10 ** 9)
        for i in range(56):
            decoder.submit(f'o{i}', ['seed'], 10 ** 9)
        first = decoder.step()
        second = decoder.step()
        elapsed = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.assertEqual([r.request_id for r in first[:7]],
                         [f'L{i}' for i in range(7)])
        self.assertEqual(first[7].request_id, 'o0')
        # The second batch must be eight deadline streams (the ordinary pool
        # cannot take a seat without breaking the billion-slot promise); the
        # spec fixes its composition but not its internal ordering.
        second_ids = {r.request_id for r in second}
        self.assertEqual(second_ids, {f'L{i}' for i in range(7)} | {'M'})
        self.assertEqual(len(second), 8)
        self.assertEqual(decoder.next_slot, 2)
        self.assertLess(peak, 8 * 1024 ** 2, f'peak {peak} bytes')
        self.assertLess(elapsed, 8.0, f'elapsed {elapsed:.2f}s')
        print(f'\nlong horizon: peak={peak / 1024:.1f} KiB, time={elapsed:.3f}s')


if __name__ == '__main__':
    unittest.main(verbosity=2)
