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

import os

from .ProblemSet import ProblemSet


COARSE_2D_STYLE = "coarse_2d"
SEEN_CONSTRAINTS_STYLE = "seen_constraints"
DEFAULT_PROBLEM_REPRESENTATION_STYLE = os.environ.get(
    "URS_PROBLEM_REP_STYLE",
    SEEN_CONSTRAINTS_STYLE,
).lower()

PROBLEM_REPRESENTATION_DIMS = {
    COARSE_2D_STYLE: 2,
    SEEN_CONSTRAINTS_STYLE: 10,
}

PROBLEM_REPRESENTATION_DIM = PROBLEM_REPRESENTATION_DIMS[DEFAULT_PROBLEM_REPRESENTATION_STYLE]


def is_asymmetric_problem(problem_name):
    return problem_name.startswith("a")


def is_multi_route_problem(problem_name):
    return "cvrp" in problem_name


def has_depot(problem_name):
    return problem_name not in ["tsp", "atsp"]


def has_prize(problem_name):
    return problem_name in ["op", "aop", "pctsp", "apctsp", "spctsp", "aspctsp"]


def has_penalty(problem_name):
    return problem_name in ["pctsp", "apctsp", "spctsp", "aspctsp"]


def has_time_window(problem_name):
    return "tw" in problem_name


def has_pickup_delivery(problem_name):
    return "pd" in problem_name


def has_backhaul(problem_name):
    return "b" in problem_name and not has_pickup_delivery(problem_name)


def has_open_route(problem_name):
    if problem_name in ["op", "aop"]:
        return False
    return (
        problem_name.startswith("o")
        or problem_name.startswith("ao")
        or problem_name.startswith("mdo")
        or problem_name.startswith("amdo")
        or problem_name.startswith("opd")
        or problem_name.startswith("aopd")
    )


def get_problem_representation_dim(style=None):
    style = _resolve_style(style)
    return PROBLEM_REPRESENTATION_DIMS[style]


def _resolve_style(style):
    style = DEFAULT_PROBLEM_REPRESENTATION_STYLE if style is None else style.lower()
    if style not in PROBLEM_REPRESENTATION_DIMS:
        valid_styles = ", ".join(sorted(PROBLEM_REPRESENTATION_DIMS))
        raise ValueError(f"Unknown problem representation style: {style}. Valid styles: {valid_styles}")
    return style


def _coarse_2d_representation(problem_name):
    return [
        int(is_asymmetric_problem(problem_name)),
        int(is_multi_route_problem(problem_name)),
    ]


def _seen_constraints_representation(problem_name):
    return [
        int(is_asymmetric_problem(problem_name)),
        int(is_multi_route_problem(problem_name)),
        int("cvrp" in problem_name),
        int(has_depot(problem_name)),
        int(has_prize(problem_name)),
        int(has_penalty(problem_name)),
        int(has_time_window(problem_name)),
        int(has_pickup_delivery(problem_name)),
        int(has_backhaul(problem_name)),
        int(has_open_route(problem_name)),
    ]


def get_problem_representations(style=None):
    """
    Generates and returns problem representations for various VRP variants.

    Supported styles:
        coarse_2d:
            0: asymmetric  - 1 if the problem uses asymmetric distances.
            1: multi_route - 1 if the problem can contain multiple routes/sub-routes.

        seen_constraints:
            0: asymmetric
            1: multi_route
            2: capacity
            3: depot
            4: prize
            5: penalty
            6: time_window
            7: pickup_delivery
            8: backhaul
            9: open_route

    The default seen_constraints style includes only primitives present in the 12
    default training problems. Fine-grained unseen constraints such as multi-depot,
    route-limit, and backhaul-priority are intentionally excluded from this global
    representation. They are still handled through node attributes, environment state,
    masks, and rewards.

    Returns:
        dict: A dictionary where keys are problem type strings (e.g., 'atsp')
              and values are binary descriptors for the requested style.

    Raises:
        AssertionError: If the resulting dictionary does not contain exactly 110 problems.
    """
    style = _resolve_style(style)
    if style == COARSE_2D_STYLE:
        representation_fn = _coarse_2d_representation
    else:
        representation_fn = _seen_constraints_representation

    problem_representation_dict = {
        problem_name: representation_fn(problem_name)
        for problem_name in ProblemSet.get_all_problem_names()
    }

    assert len(problem_representation_dict) == 110, f"problem_representation_dict should contain 110 problems, but got {len(problem_representation_dict)}"
    assert all(len(rep) == get_problem_representation_dim(style) for rep in problem_representation_dict.values())

    return problem_representation_dict



