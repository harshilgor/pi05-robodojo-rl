import unittest
from unittest import mock
import numpy as np
import wide_state as w


class Wide(unittest.TestCase):
    def test_normal_readings_do_not_change(self):
        x = np.r_[np.random.default_rng(0).uniform(-1, 1, 100000), np.linspace(-1, 1, 257)[:-1]]
        old = w.numbers(x)
        with mock.patch.object(w, 'ON', True):
            self.assertTrue(np.array_equal(w.numbers(x), old))
            self.assertTrue(np.array_equal(w.numbers(x.astype(np.float32)), np.digitize(x.astype(np.float32), np.linspace(-1, 1, 257)[:-1])-1))

    def test_readings_past_the_ends_continue(self):
        self.assertEqual(w.numbers([-1.5, 1.5]).tolist(), [-1, 255])
        with mock.patch.object(w, 'ON', True):
            self.assertEqual(w.numbers([-1.5, 1., 1.5, 9, -9]).tolist(), [-64, 256, 320, 511, -256])


if __name__ == '__main__':
    unittest.main()
