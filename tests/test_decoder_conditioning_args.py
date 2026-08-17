import argparse
import contextlib
import io
import unittest

from args import obtain_all_hyperparameters


class DecoderConditioningArgsTest(unittest.TestCase):
    def _parse_args(self, argv):
        parser = argparse.ArgumentParser()
        obtain_all_hyperparameters(parser)
        return parser.parse_args(argv)

    def test_wdad_is_default_decoder_conditioning(self):
        args = self._parse_args([])
        self.assertEqual(args.decoder_conditioning, "wdad")

    def test_hyper_decoder_conditioning_is_available(self):
        args = self._parse_args(["--decoder_conditioning", "hyper"])
        self.assertEqual(args.decoder_conditioning, "hyper")

    def test_invalid_decoder_conditioning_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self._parse_args(["--decoder_conditioning", "invalid"])


if __name__ == "__main__":
    unittest.main()
