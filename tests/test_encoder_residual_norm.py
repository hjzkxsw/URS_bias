import importlib.util
import unittest

from problem.ProblemRep import (
    ENCODER_RESIDUAL_NORM_REPRESENTATION_DIM,
    ENCODER_RESIDUAL_NORM_REPRESENTATION_FEATURES,
    get_encoder_residual_norm_problem_representation,
    get_problem_representations,
)
from problem.ProblemSet import ProblemSet


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


class EncoderResidualNormRepresentationTests(unittest.TestCase):
    def test_full_problem_representation_remains_thirteen_dimensional(self):
        reps = get_problem_representations()

        self.assertEqual(len(reps), 110)
        self.assertTrue(all(len(rep) == 13 for rep in reps.values()))
        self.assertEqual(reps["tsp"], [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(reps["acvrp"], [1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0])

    def test_encoder_residual_norm_uses_two_structure_features(self):
        self.assertEqual(ENCODER_RESIDUAL_NORM_REPRESENTATION_DIM, 2)
        self.assertEqual(ENCODER_RESIDUAL_NORM_REPRESENTATION_FEATURES, ("asymmetric", "multi_path"))

    def test_encoder_residual_norm_maps_representative_structure_combinations(self):
        self.assertEqual(get_encoder_residual_norm_problem_representation("tsp"), [0, 0])
        self.assertEqual(get_encoder_residual_norm_problem_representation("atsp"), [1, 0])
        self.assertEqual(get_encoder_residual_norm_problem_representation("cvrp"), [0, 1])
        self.assertEqual(get_encoder_residual_norm_problem_representation("acvrp"), [1, 1])

    def test_training_problem_structure_groups(self):
        groups = {(0, 0): set(), (1, 0): set(), (0, 1): set(), (1, 1): set()}
        for problem_name in ProblemSet.get(name="train_problem_list"):
            groups[tuple(get_encoder_residual_norm_problem_representation(problem_name))].add(problem_name)

        self.assertEqual(groups[(0, 0)], {"op", "tsp", "pctsp", "pdtsp"})
        self.assertEqual(groups[(1, 0)], {"atsp"})
        self.assertEqual(groups[(0, 1)], {"cvrp", "cvrpb", "ocvrp", "cvrptw", "ocvrptw"})
        self.assertEqual(groups[(1, 1)], {"acvrp", "acvrpbtw"})


@unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed")
class EncoderResidualNormModuleTests(unittest.TestCase):
    def test_modulation_shape_is_independent_from_full_problem_rep_dim(self):
        from model.Model_LIB import ProblemConditionedAddAndInstanceNormalization

        module = ProblemConditionedAddAndInstanceNormalization(
            embedding_dim=8,
            encoder_residual_norm_rep_dim=2,
            problem_rep_dim=13,
        )

        self.assertEqual(tuple(module.delta.shape), (2, 24))

    def test_zero_initialized_modulation_matches_baseline_add_norm(self):
        import torch

        from model.Model_LIB import AddAndInstanceNormalization, ProblemConditionedAddAndInstanceNormalization

        baseline = AddAndInstanceNormalization(embedding_dim=4)
        conditioned = ProblemConditionedAddAndInstanceNormalization(
            embedding_dim=4,
            encoder_residual_norm_rep_dim=2,
        )
        conditioned.norm.load_state_dict(baseline.norm.state_dict())

        input1 = torch.randn(2, 5, 4)
        input2 = torch.randn(2, 5, 4)
        residual_norm_representation = torch.tensor([1, 1], dtype=torch.float32)

        torch.testing.assert_close(
            conditioned(input1, input2, residual_norm_representation),
            baseline(input1, input2),
        )


if __name__ == "__main__":
    unittest.main()
