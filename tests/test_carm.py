from types import SimpleNamespace
import unittest

import torch

from env.UniVRPEnv import UniVRPEnv
from env.mask.capacity_constraint_mask import capacity_constraint_mask
from env.mask.mask_registry import mask_registry
from model.Model import Model, StateAttrFiLMModule, build_dynamic_constraint_state
from problem.ProblemRep import (
    DECODER_HYPER_REPRESENTATION_DIM,
    PROBLEM_REPRESENTATION_DIM,
    get_decoder_hyper_representations,
    get_problem_representations,
)


class ProblemRepresentationTests(unittest.TestCase):
    def test_keeps_thirteen_static_bits_for_bias_conditioning(self):
        representations = get_problem_representations()

        self.assertEqual(len(representations), 110)
        self.assertTrue(
            all(len(rep) == PROBLEM_REPRESENTATION_DIM for rep in representations.values())
        )
        self.assertEqual(PROBLEM_REPRESENTATION_DIM, 13)
        self.assertEqual(representations["tsp"], [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(representations["cvrp"], [0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0])

    def test_uses_two_structural_bits_for_decoder_hypernetwork(self):
        representations = get_decoder_hyper_representations()

        self.assertEqual(len(representations), 110)
        self.assertTrue(
            all(len(rep) == DECODER_HYPER_REPRESENTATION_DIM for rep in representations.values())
        )
        self.assertEqual(representations["tsp"], [0, 0])
        self.assertEqual(representations["atsp"], [1, 0])
        self.assertEqual(representations["cvrp"], [0, 1])
        self.assertEqual(representations["acvrp"], [1, 1])


class DynamicConstraintStateTests(unittest.TestCase):
    def test_builds_normalized_state_for_combined_vrp_constraints(self):
        state = SimpleNamespace(
            load=torch.tensor([[0.75, 0.25]]),
            length=torch.tensor([[1.0, 2.5]]),
            route_limit=torch.tensor([[4.0]]),
            time=torch.tensor([[0.5, 2.0]]),
            time_horizon=torch.tensor([[3.0]]),
            tour_maxlength=torch.tensor([[4.0, 4.0]]),
            initial_tour_budget=torch.tensor([[4.0]]),
            collected_prize=torch.tensor([[0.0, 0.0]]),
            current_pickup=torch.tensor([[0.0, 0.0]]),
            pickup_delivery_pair_count=50,
        )

        attr = build_dynamic_constraint_state(state, "ocvrpltw")

        expected = torch.tensor(
            [[
                [0.75, 0.75, 5.0 / 6.0, 0.0, 0.0, 0.0],
                [0.25, 0.375, 1.0 / 3.0, 0.0, 0.0, 0.0],
            ]]
        )
        torch.testing.assert_close(attr, expected)

    def test_uses_problem_specific_budget_and_progress_dimensions(self):
        state = SimpleNamespace(
            load=torch.tensor([[1.0]]),
            length=torch.tensor([[0.0]]),
            route_limit=torch.tensor([[float("inf")]]),
            time=torch.tensor([[0.0]]),
            time_horizon=torch.tensor([[float("inf")]]),
            tour_maxlength=torch.tensor([[1.0]]),
            initial_tour_budget=torch.tensor([[4.0]]),
            collected_prize=torch.tensor([[0.4]]),
            current_pickup=torch.tensor([[10.0]]),
            pickup_delivery_pair_count=50,
        )

        op_attr = build_dynamic_constraint_state(state, "op")
        pctsp_attr = build_dynamic_constraint_state(state, "pctsp")
        pdtsp_attr = build_dynamic_constraint_state(state, "pdtsp")

        torch.testing.assert_close(op_attr, torch.tensor([[[0.0, 0.0, 0.0, 0.25, 0.0, 0.0]]]))
        torch.testing.assert_close(pctsp_attr, torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.6, 0.0]]]))
        torch.testing.assert_close(pdtsp_attr, torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.2]]]))


class FutureGuidedMaskTests(unittest.TestCase):
    def test_observes_unvisited_infeasible_nodes_but_masks_visited_customers(self):
        env = UniVRPEnv()
        env.batch_size = 1
        env.pomo_size = 1
        env.problem_size = 3
        env.depot_num = 1
        env.selected_node_list = torch.tensor([[[0, 2]]])
        env.current_node = torch.tensor([[2]])
        env.depot_node_demand = torch.tensor([[0.0, 0.9, 0.1, 0.8]])
        env.load = torch.tensor([[0.2]])

        fge_mask = env.get_fge_mask()
        capacity_mask = capacity_constraint_mask(env)

        self.assertEqual(fge_mask[0, 0, 0].item(), 0.0)
        self.assertEqual(fge_mask[0, 0, 1].item(), 0.0)
        self.assertEqual(fge_mask[0, 0, 2].item(), float("-inf"))
        self.assertEqual(capacity_mask[0, 0, 1].item(), float("-inf"))


class StateAttrFiLMModuleTests(unittest.TestCase):
    def test_starts_with_identity_feature_modulation(self):
        module = StateAttrFiLMModule(context_dim=6, embedding_dim=4)
        attr = torch.tensor([[[0.5, 0.25, 0.75, 0.0, 0.0, 0.0]]])
        q_first = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
        q_last = torch.tensor([[[4.0, 3.0, 2.0, 1.0]]])

        output = module(attr, q_first, q_last)
        projected_context = module.W_cat(torch.cat([q_first, q_last, attr], dim=-1))

        torch.testing.assert_close(output, projected_context)


class CarmRolloutTests(unittest.TestCase):
    def test_completes_a_cvrp_rollout_with_fge_and_full_feasibility_mask(self):
        torch.manual_seed(7)
        model = Model(
            embedding_dim=16,
            encoder_layer_num=1,
            ff_hidden_dim=32,
            logit_clipping=10,
            demand_max1=True,
            eval_type="greedy",
        )
        model.eval()
        env = UniVRPEnv()
        env.load_problems(
            batch_size=2,
            problem_name="cvrp",
            problem_size=6,
            pomo_size=3,
            device=torch.device("cpu"),
            capacity=50,
        )
        representation = torch.tensor(
            get_problem_representations()["cvrp"], dtype=torch.float32
        )
        decoder_hyper_representation = torch.tensor(
            get_decoder_hyper_representations()["cvrp"], dtype=torch.float32
        )
        mask_fn = mask_registry.build_combined_mask("cvrp")

        reset_state, _, _ = env.reset()
        model.decoder.assign(representation, decoder_hyper_representation)
        model.pre_forward(reset_state, "cvrp", representation)
        state, reward, done = env.pre_step()
        while not done:
            selected, _ = model(state, env.get_local_feature())
            state, reward, done = env.step(selected, mask_fn=mask_fn)

        self.assertTrue(torch.isfinite(reward).all())
        self.assertTrue(env.finished.all())

    def test_backpropagates_through_checkpointed_decoder_attention(self):
        torch.manual_seed(13)
        model = Model(
            embedding_dim=16,
            encoder_layer_num=1,
            ff_hidden_dim=32,
            logit_clipping=10,
            demand_max1=True,
            eval_type="sampling",
        )
        model.train()
        env = UniVRPEnv()
        env.load_problems(
            batch_size=2,
            problem_name="cvrp",
            problem_size=6,
            pomo_size=3,
            device=torch.device("cpu"),
            capacity=50,
        )
        representation = torch.tensor(
            get_problem_representations()["cvrp"], dtype=torch.float32
        )
        decoder_hyper_representation = torch.tensor(
            get_decoder_hyper_representations()["cvrp"], dtype=torch.float32
        )
        mask_fn = mask_registry.build_combined_mask("cvrp")

        reset_state, _, _ = env.reset()
        model.decoder.assign(representation, decoder_hyper_representation)
        model.pre_forward(reset_state, "cvrp", representation)
        state, _, done = env.pre_step()
        log_probabilities = []
        while not done:
            selected, probability = model(state, env.get_local_feature())
            state, _, done = env.step(selected, mask_fn=mask_fn)
            log_probabilities.append(probability.log())

        torch.stack(log_probabilities).sum().backward()

        for parameter in model.decoder.state_attr_carm.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())


if __name__ == "__main__":
    unittest.main()
