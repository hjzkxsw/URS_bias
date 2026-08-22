import importlib.util
import unittest


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed")
class ConstraintIA3ModuleTests(unittest.TestCase):
    def test_initial_scale_is_identity(self):
        import torch

        from model.Model_LIB import ConstraintIA3Module

        module = ConstraintIA3Module(
            4,
            embedding_dim=8,
            ff_hidden_dim=16,
            problem_rep_dim=13,
            ia3_problem_rep_dim=2,
        )
        problem_representation = torch.tensor([1, 0], dtype=torch.float32)

        torch.testing.assert_close(module(problem_representation), torch.ones(4))

    def test_composes_active_structure_deltas(self):
        import torch

        from model.Model_LIB import ConstraintIA3Module

        module = ConstraintIA3Module(
            3,
            embedding_dim=8,
            ff_hidden_dim=16,
            problem_rep_dim=13,
            ia3_problem_rep_dim=2,
        )
        with torch.no_grad():
            module.delta[0] = torch.tensor([0.1, 0.2, 0.3])
            module.delta[1] = torch.tensor([0.4, 0.5, 0.6])
        problem_representation = torch.tensor([1, 1], dtype=torch.float32)

        expected = torch.tensor([1.5, 1.7, 1.9])
        torch.testing.assert_close(module(problem_representation), expected)

    def test_batched_problem_representation_broadcasts_over_nodes(self):
        import torch

        from model.Model_LIB import ConstraintIA3Module

        module = ConstraintIA3Module(
            3,
            embedding_dim=8,
            ff_hidden_dim=16,
            problem_rep_dim=13,
            ia3_problem_rep_dim=2,
        )
        problem_representation = torch.tensor(
            [
                [1, 0],
                [0, 1],
            ],
            dtype=torch.float32,
        )

        scale = module(problem_representation)

        self.assertEqual(scale.shape, (2, 1, 3))

    def test_ia3_dim_is_independent_from_full_problem_rep_dim(self):
        from model.Model_LIB import ConstraintIA3Module

        module = ConstraintIA3Module(
            5,
            embedding_dim=8,
            ff_hidden_dim=16,
            problem_rep_dim=13,
            ia3_problem_rep_dim=2,
        )

        self.assertEqual(tuple(module.delta.shape), (2, 5))


if __name__ == "__main__":
    unittest.main()
