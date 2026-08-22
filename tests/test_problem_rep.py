import unittest

from problem.ProblemRep import (
    PROBLEM_REPRESENTATION_DIM,
    PROBLEM_REPRESENTATION_FEATURES,
    get_problem_representations,
)


class ProblemRepresentationTests(unittest.TestCase):
    def test_uses_two_structure_features(self):
        reps = get_problem_representations()

        self.assertEqual(len(reps), 110)
        self.assertEqual(PROBLEM_REPRESENTATION_DIM, 2)
        self.assertEqual(PROBLEM_REPRESENTATION_FEATURES, ("asymmetric", "multi_path"))
        self.assertTrue(all(len(rep) == PROBLEM_REPRESENTATION_DIM for rep in reps.values()))

    def test_maps_all_four_structure_combinations(self):
        reps = get_problem_representations()

        self.assertEqual(reps["tsp"], [0, 0])
        self.assertEqual(reps["atsp"], [1, 0])
        self.assertEqual(reps["cvrp"], [0, 1])
        self.assertEqual(reps["acvrp"], [1, 1])

    def test_maps_single_path_families(self):
        reps = get_problem_representations()

        self.assertEqual(reps["op"], [0, 0])
        self.assertEqual(reps["aop"], [1, 0])
        self.assertEqual(reps["pdtsp"], [0, 0])
        self.assertEqual(reps["apdtsp"], [1, 0])
        self.assertEqual(reps["pctsp"], [0, 0])
        self.assertEqual(reps["apctsp"], [1, 0])

    def test_maps_multi_path_families(self):
        reps = get_problem_representations()

        self.assertEqual(reps["ocvrp"], [0, 1])
        self.assertEqual(reps["aocvrp"], [1, 1])
        self.assertEqual(reps["mdcvrp"], [0, 1])
        self.assertEqual(reps["amdcvrp"], [1, 1])
        self.assertEqual(reps["opdcvrp"], [0, 1])
        self.assertEqual(reps["aopdcvrp"], [1, 1])


if __name__ == "__main__":
    unittest.main()
