import argparse
import unittest

from args import obtain_all_hyperparameters


class OptimizerArgumentTests(unittest.TestCase):
    def _parse(self, args):
        parser = obtain_all_hyperparameters(argparse.ArgumentParser())
        return parser.parse_args(args)

    def test_defaults_to_sgd(self):
        args = self._parse([])

        self.assertEqual(args.optimizer_type, "SGD")
        self.assertEqual(args.sgd_momentum, 0.9)
        self.assertFalse(args.sgd_nesterov)

    def test_keeps_adamw_available_for_ablation(self):
        args = self._parse(["--optimizer_type", "AdamW"])

        self.assertEqual(args.optimizer_type, "AdamW")


if __name__ == "__main__":
    unittest.main()
