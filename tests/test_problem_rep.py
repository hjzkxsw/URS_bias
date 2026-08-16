import unittest

from problem.ProblemRep import (
    COARSE_2D_STYLE,
    PROBLEM_REPRESENTATION_DIM,
    SEEN_CONSTRAINTS_STYLE,
    get_problem_representation_dim,
    get_problem_representations,
)


class ProblemRepresentationTests(unittest.TestCase):
    def test_default_uses_training_seen_constraint_representation(self):
        reps = get_problem_representations()

        self.assertEqual(len(reps), 110)
        self.assertTrue(all(len(rep) == PROBLEM_REPRESENTATION_DIM for rep in reps.values()))
        self.assertEqual(PROBLEM_REPRESENTATION_DIM, 10)
        self.assertEqual(get_problem_representation_dim(), 10)

    def test_coarse_two_dimensional_style_remains_available(self):
        reps = get_problem_representations(style=COARSE_2D_STYLE)

        self.assertEqual(get_problem_representation_dim(COARSE_2D_STYLE), 2)
        self.assertEqual(reps["tsp"], [0, 0])
        self.assertEqual(reps["atsp"], [1, 0])
        self.assertEqual(reps["pdtsp"], [0, 0])
        self.assertEqual(reps["apdtsp"], [1, 0])
        self.assertEqual(reps["amdocvrpbpltw"], [1, 1])

    def test_seen_constraint_style_maps_training_primitives(self):
        reps = get_problem_representations(style=SEEN_CONSTRAINTS_STYLE)

        self.assertEqual(get_problem_representation_dim(SEEN_CONSTRAINTS_STYLE), 10)
        self.assertEqual(reps["tsp"], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(reps["atsp"], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(reps["op"], [0, 0, 0, 1, 1, 0, 0, 0, 0, 0])
        self.assertEqual(reps["pctsp"], [0, 0, 0, 1, 1, 1, 0, 0, 0, 0])
        self.assertEqual(reps["pdtsp"], [0, 0, 0, 1, 0, 0, 0, 1, 0, 0])
        self.assertEqual(reps["cvrp"], [0, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(reps["cvrpb"], [0, 1, 1, 1, 0, 0, 0, 0, 1, 0])
        self.assertEqual(reps["ocvrptw"], [0, 1, 1, 1, 0, 0, 1, 0, 0, 1])
        self.assertEqual(reps["acvrpbtw"], [1, 1, 1, 1, 0, 0, 1, 0, 1, 0])

    def test_unseen_constraints_do_not_add_problem_conditioning_dimensions(self):
        reps = get_problem_representations(style=SEEN_CONSTRAINTS_STYLE)

        self.assertEqual(reps["amdocvrpbpltw"], [1, 1, 1, 1, 0, 0, 1, 0, 1, 1])
        self.assertEqual(reps["amdcvrpbpltw"], [1, 1, 1, 1, 0, 0, 1, 0, 1, 0])


if __name__ == "__main__":
    unittest.main()
