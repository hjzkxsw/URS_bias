'''
Copyright (C) 2026  CIAM Group, Southern University of Science and Technology, Shenzhen, China.

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as published
by the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
'''

from .ProblemSet import ProblemSet


PROBLEM_REPRESENTATION_DIM = 2


def is_asymmetric_problem(problem_name):
    return problem_name.startswith("a")


def is_multi_route_problem(problem_name):
    return "cvrp" in problem_name


def get_problem_representations():
    """
    Generates and returns coarse problem representations for various VRP variants.

    Each vector is a 2-dimensional binary descriptor used for model conditioning:
        0: asymmetric  - 1 if the problem uses asymmetric distances.
        1: multi_route - 1 if the problem can contain multiple routes/sub-routes.

    Fine-grained constraints (e.g., time windows, backhauls, multi-depot, route limits)
    are intentionally excluded from this global representation so zero-shot variants do
    not activate unseen problem-conditioning dimensions. Those constraints are still
    represented through node attributes, environment state, masks, and rewards.

    Returns:
        dict: A dictionary where keys are problem type strings (e.g., 'atsp')
              and values are 2-bit coarse descriptors.

    Raises:
        AssertionError: If the resulting dictionary does not contain exactly 110 problems.
    """
    problem_representation_dict = {
        problem_name: [
            int(is_asymmetric_problem(problem_name)),
            int(is_multi_route_problem(problem_name)),
        ]
        for problem_name in ProblemSet.get_all_problem_names()
    }

    assert len(problem_representation_dict) == 110, f"problem_representation_dict should contain 110 problems, but got {len(problem_representation_dict)}"
    assert all(len(rep) == PROBLEM_REPRESENTATION_DIM for rep in problem_representation_dict.values())

    return problem_representation_dict



