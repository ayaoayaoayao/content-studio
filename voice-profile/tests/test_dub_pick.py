# 验证句尾截断的版本不会被自动挑版逻辑选中。
# 运行：uv run -q --with numpy python -m unittest discover -s voice-profile/tests -p 'test_dub*.py'
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dub_pick import choose, tail_silence

SR = 24000


def speech(seconds, tail=0.0):
    t = np.arange(int(SR * seconds)) / SR
    return np.concatenate([0.5 * np.sin(2 * np.pi * 220 * t), np.zeros(int(SR * tail))])


class TailTest(unittest.TestCase):
    def test_cut_off_has_no_tail(self):
        self.assertLess(tail_silence(speech(1.0), SR), 0.04)

    def test_finished_has_tail(self):
        self.assertGreaterEqual(tail_silence(speech(1.0, tail=0.1), SR), 0.04)


class ChooseTest(unittest.TestCase):
    def test_skip_cut_off_even_if_asr_is_perfect(self):
        rows = [{'file': 'a', 'tail': 0.0, 'cer': 0.0}, {'file': 'b', 'tail': 0.1, 'cer': 0.05}]
        self.assertEqual(choose(rows)['file'], 'b')

    def test_fewest_errors_then_longer_tail(self):
        rows = [{'file': 'a', 'tail': 0.06, 'cer': 0.04}, {'file': 'b', 'tail': 0.04, 'cer': 0.0},
                {'file': 'c', 'tail': 0.2, 'cer': 0.0}]
        self.assertEqual(choose(rows)['file'], 'c')

    def test_all_cut_off(self):
        self.assertIsNone(choose([{'file': 'a', 'tail': 0.02, 'cer': 0.0}]))


if __name__ == '__main__':
    unittest.main()
