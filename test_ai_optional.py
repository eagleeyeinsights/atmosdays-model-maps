"""The maps draw without the private AtmosDays AI code: python -m unittest test_ai_optional"""
import subprocess
import sys
import unittest

# A None entry in sys.modules makes "import ml" fail as it does when ml/ isn't there.
WITHOUT = "import sys; sys.modules['ml'] = None; import render_models as rm; "


def run(code):
    return subprocess.run([sys.executable, "-c", WITHOUT + code], capture_output=True, text=True, timeout=300)


class WithoutTheAiCode(unittest.TestCase):
    def test_every_other_model_is_there(self):
        r = run("assert 'atmosai' not in rm.MODELS; print(len(rm.MODELS), rm.DEFAULT_MODELS == list(rm.MODELS))")
        self.assertEqual(r.returncode, 0, r.stderr)
        count, same = r.stdout.split()
        self.assertGreater(int(count), 15)
        self.assertEqual(same, "True")

    def test_asking_for_the_ai_stops_with_a_clear_message(self):
        r = run("sys.argv = ['maps', '--models', 'atmosai', '--out', 'out']; rm.main()")
        self.assertEqual(r.returncode, 2)
        self.assertIn("atmosdays-ai", r.stderr)


if __name__ == "__main__":
    unittest.main()
