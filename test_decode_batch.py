import unittest

from decode_batch import BigramModel, CapacityExceeded, Decoder, Result


class DecoderTests(unittest.TestCase):
    def setUp(self):
        self.model = BigramModel(('a', 'b', 'c', 'end'),
                                 ((0, 4, 4, 1), (0, 0, 0, 4), (0, 0, 4, 0), (0, 0, 0, 4)),
                                 'end')

    def test_round_robin_admission_and_slot_reuse(self):
        decoder = Decoder(self.model, capacity=2, batch_size=1)
        decoder.submit('one', ['a'], 4)
        decoder.submit('two', ['c'], 2)
        with self.assertRaises(CapacityExceeded):
            decoder.submit('three', ['b'], 1)
        self.assertEqual(decoder.step(), (Result('one', 'b'),))
        self.assertEqual(decoder.step(), (Result('two', 'c'),))
        self.assertEqual(decoder.step(), (Result('one', '', 'end'),))
        decoder.submit('three', ['a'], 1)
        self.assertEqual(decoder.step(), (Result('two', 'c', 'limit'),))
        self.assertEqual(decoder.step(), (Result('three', 'b', 'limit'),))
        self.assertEqual(decoder.step(), ())

    def test_batch_isolates_generation_state_and_rejects_invalid_input(self):
        decoder = Decoder(self.model, capacity=2, batch_size=2)
        with self.assertRaisesRegex(ValueError, 'known non-end'):
            decoder.submit('invalid', ['unknown'], 2)
        decoder.submit('one', ['a'], 2)
        decoder.submit('two', ['b'], 2)
        with self.assertRaisesRegex(ValueError, 'unique'):
            decoder.submit('one', ['c'], 2)
        self.assertEqual(decoder.step(), (Result('one', 'b'), Result('two', '', 'end')))
        self.assertEqual(decoder.step(), (Result('one', '', 'end'),))
