import unittest

from problem.ProblemRep import (
    ENCODER_IA3_REPRESENTATION_DIM,
    ENCODER_IA3_REPRESENTATION_FEATURES,
    PROBLEM_REPRESENTATION_DIM,
    PROBLEM_REPRESENTATION_FEATURES,
    get_encoder_ia3_problem_representation,
    get_problem_representations,
)


class ProblemRepresentationTests(unittest.TestCase):
    def test_keeps_full_thirteen_feature_problem_representation(self):
        reps = get_problem_representations()

        self.assertEqual(len(reps), 110)
        self.assertEqual(PROBLEM_REPRESENTATION_DIM, 13)
        self.assertEqual(
            PROBLEM_REPRESENTATION_FEATURES,
            (
                "identifier",
                "coordinates",
                "demand",
                "prize",
                "penalty",
                "early_time",
                "late_time",
                "service_time",
                "depot",
                "pickup",
                "delivery",
                "multi_route",
                "open_route",
            ),
        )
        self.assertTrue(all(len(rep) == PROBLEM_REPRESENTATION_DIM for rep in reps.values()))

    def test_keeps_original_full_representation_mappings(self):
        reps = get_problem_representations()

        self.assertEqual(reps["tsp"], [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(reps["atsp"], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(reps["cvrp"], [0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0])
        self.assertEqual(reps["acvrp"], [1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0])
        self.assertEqual(reps["opdcvrp"], [0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

    def test_ia3_uses_two_structure_features(self):
        self.assertEqual(ENCODER_IA3_REPRESENTATION_DIM, 2)
        self.assertEqual(ENCODER_IA3_REPRESENTATION_FEATURES, ("asymmetric", "multi_path"))

    def test_ia3_maps_all_four_structure_combinations(self):
        self.assertEqual(get_encoder_ia3_problem_representation("tsp"), [0, 0])
        self.assertEqual(get_encoder_ia3_problem_representation("atsp"), [1, 0])
        self.assertEqual(get_encoder_ia3_problem_representation("cvrp"), [0, 1])
        self.assertEqual(get_encoder_ia3_problem_representation("acvrp"), [1, 1])

    def test_ia3_maps_other_families(self):
        self.assertEqual(get_encoder_ia3_problem_representation("pdtsp"), [0, 0])
        self.assertEqual(get_encoder_ia3_problem_representation("apdtsp"), [1, 0])
        self.assertEqual(get_encoder_ia3_problem_representation("mdcvrp"), [0, 1])
        self.assertEqual(get_encoder_ia3_problem_representation("amdcvrp"), [1, 1])
        self.assertEqual(get_encoder_ia3_problem_representation("opdcvrp"), [0, 1])
        self.assertEqual(get_encoder_ia3_problem_representation("aopdcvrp"), [1, 1])


if __name__ == "__main__":
    unittest.main()
