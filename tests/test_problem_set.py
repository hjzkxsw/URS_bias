import unittest

from problem.ProblemSet import ProblemSet


class ProblemSetTests(unittest.TestCase):
    def test_acvrpbtw_is_default_training_problem(self):
        self.assertIn("acvrpbtw", ProblemSet.train_problem_list)
        self.assertNotIn("acvrpbtw", ProblemSet.zero_shot_list)

    def test_training_and_zero_shot_counts_track_all_evaluated_problems(self):
        self.assertEqual(len(ProblemSet.all_evaluated_list), 110)
        self.assertEqual(len(ProblemSet.train_problem_list), 12)
        self.assertEqual(len(ProblemSet.zero_shot_list), 98)
        self.assertEqual(
            set(ProblemSet.all_evaluated_list),
            set(ProblemSet.train_problem_list) | set(ProblemSet.zero_shot_list),
        )
        self.assertFalse(set(ProblemSet.train_problem_list) & set(ProblemSet.zero_shot_list))


if __name__ == "__main__":
    unittest.main()
