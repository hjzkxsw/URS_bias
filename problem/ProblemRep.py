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


def _is_asymmetric_problem(problem_name):
    return int(problem_name.startswith("a"))


def _is_multi_route_problem(problem_name):
    return int("cvrp" in problem_name)


def get_problem_representations():
    """
    Generates compact structural representations for all routing problems.

    The representation intentionally keeps only problem structure:
        0: asymmetric  - 1 for asymmetric problems, 0 for symmetric problems.
        1: multi_route - 1 for CVRP-family multi-route problems, 0 for single-route problems.

    Dynamic constraints are handled by CARM at decode time instead of being
    duplicated in the static problem representation.

    Returns:
        dict: A dictionary where keys are problem type strings (e.g., 'atsp')
              and values are 2-bit structural attribute lists.

    Raises:
        AssertionError: If the resulting dictionary does not contain exactly 110 problems.
    """
    problem_representation_dict = {
        problem_name: [
            _is_asymmetric_problem(problem_name),
            _is_multi_route_problem(problem_name),
        ]
        for problem_name in ProblemSet.get_all_problem_names()
    }

    assert len(problem_representation_dict) == 110, f"problem_representation_dict should contain 110 problems, but got {len(problem_representation_dict)}"
    assert all(len(rep) == PROBLEM_REPRESENTATION_DIM for rep in problem_representation_dict.values())

    return problem_representation_dict



