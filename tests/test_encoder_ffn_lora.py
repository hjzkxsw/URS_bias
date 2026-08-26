import importlib.util
import unittest

from problem.ProblemRep import (
    ENCODER_FFN_LORA_REPRESENTATION_DIM,
    ENCODER_FFN_LORA_REPRESENTATION_FEATURES,
    get_encoder_ffn_lora_problem_representation,
    get_problem_representations,
)
from problem.ProblemSet import ProblemSet


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


class EncoderFFNLoRARepresentationTests(unittest.TestCase):
    def test_full_problem_representation_remains_thirteen_dimensional(self):
        reps = get_problem_representations()

        self.assertEqual(len(reps), 110)
        self.assertTrue(all(len(rep) == 13 for rep in reps.values()))
        self.assertEqual(reps["tsp"], [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(reps["acvrp"], [1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0])

    def test_encoder_ffn_lora_uses_two_structure_features(self):
        self.assertEqual(ENCODER_FFN_LORA_REPRESENTATION_DIM, 2)
        self.assertEqual(ENCODER_FFN_LORA_REPRESENTATION_FEATURES, ("asymmetric", "multi_path"))

    def test_encoder_ffn_lora_maps_representative_structure_combinations(self):
        self.assertEqual(get_encoder_ffn_lora_problem_representation("tsp"), [0, 0])
        self.assertEqual(get_encoder_ffn_lora_problem_representation("atsp"), [1, 0])
        self.assertEqual(get_encoder_ffn_lora_problem_representation("cvrp"), [0, 1])
        self.assertEqual(get_encoder_ffn_lora_problem_representation("acvrp"), [1, 1])

    def test_training_problem_structure_groups(self):
        groups = {(0, 0): set(), (1, 0): set(), (0, 1): set(), (1, 1): set()}
        for problem_name in ProblemSet.get(name="train_problem_list"):
            groups[tuple(get_encoder_ffn_lora_problem_representation(problem_name))].add(problem_name)

        self.assertEqual(groups[(0, 0)], {"op", "tsp", "pctsp", "pdtsp"})
        self.assertEqual(groups[(1, 0)], {"atsp"})
        self.assertEqual(groups[(0, 1)], {"cvrp", "cvrpb", "ocvrp", "cvrptw", "ocvrptw"})
        self.assertEqual(groups[(1, 1)], {"acvrp", "acvrpbtw"})


@unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed")
class EncoderFFNLoRAModuleTests(unittest.TestCase):
    def test_lora_shapes_are_independent_from_full_problem_rep_dim(self):
        from model.Model_LIB import Feed_Forward_Module

        module = Feed_Forward_Module(
            embedding_dim=8,
            ff_hidden_dim=16,
            encoder_ffn_lora_rep_dim=2,
            ffn_lora_rank=3,
            ffn_lora_alpha=6,
            problem_rep_dim=13,
        )

        self.assertEqual(tuple(module.lora_w1.lora_a.shape), (2, 3, 8))
        self.assertEqual(tuple(module.lora_w1.lora_b.shape), (2, 16, 3))
        self.assertEqual(tuple(module.lora_w2.lora_a.shape), (2, 3, 16))
        self.assertEqual(tuple(module.lora_w2.lora_b.shape), (2, 8, 3))

    def test_zero_initialized_lora_starts_as_no_op(self):
        import torch

        from model.Model_LIB import Feed_Forward_Module

        module = Feed_Forward_Module(
            embedding_dim=4,
            ff_hidden_dim=8,
            encoder_ffn_lora_rep_dim=2,
            ffn_lora_rank=2,
            ffn_lora_alpha=4,
        )
        input1 = torch.randn(2, 5, 4)
        lora_representation = torch.tensor([1, 1], dtype=torch.float32)

        baseline_output = module.W2(torch.relu(module.W1(input1)))
        lora_output = module(input1, lora_representation)

        torch.testing.assert_close(lora_output, baseline_output)


if __name__ == "__main__":
    unittest.main()
