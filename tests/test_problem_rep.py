import unittest

from problem.ProblemRep import PROBLEM_REPRESENTATION_DIM, get_problem_representations


class ProblemRepresentationTests(unittest.TestCase):
    def test_uses_coarse_two_dimensional_representation(self):
        reps = get_problem_representations()

        self.assertEqual(len(reps), 110)
        self.assertTrue(all(len(rep) == PROBLEM_REPRESENTATION_DIM for rep in reps.values()))
        self.assertEqual(PROBLEM_REPRESENTATION_DIM, 2)

    def test_maps_symmetric_and_asymmetric_single_route_problems(self):
        reps = get_problem_representations()

        self.assertEqual(reps["tsp"], [0, 0])
        self.assertEqual(reps["atsp"], [1, 0])
        self.assertEqual(reps["pdtsp"], [0, 0])
        self.assertEqual(reps["apdtsp"], [1, 0])

    def test_maps_cvrp_family_to_multi_route(self):
        reps = get_problem_representations()

        self.assertEqual(reps["cvrp"], [0, 1])
        self.assertEqual(reps["acvrp"], [1, 1])
        self.assertEqual(reps["acvrpbtw"], [1, 1])
        self.assertEqual(reps["mdcvrp"], [0, 1])
        self.assertEqual(reps["amdocvrpbpltw"], [1, 1])
        self.assertEqual(reps["pdcvrp"], [0, 1])
        self.assertEqual(reps["aopdcvrp"], [1, 1])


if __name__ == "__main__":
    unittest.main()
