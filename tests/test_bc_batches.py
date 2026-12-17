from copy import deepcopy
import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from policy import BalancedReplaySampler, GeneralPolicy, StochasticGeneralPolicy, _packed_routes, fit_bc


class BCBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_cpu_matches_original_minibatches_across_epochs(self):
        torch.manual_seed(7)
        ids = torch.tensor([0, 1, 0, 2, 0, 2, 0, 1, 0, 0])
        train = torch.randn(10, 39), torch.rand(10, 4), ids
        weights = torch.linspace(0.5, 1.5, 10)
        for balanced in (False, True):
            with self.subTest(balanced=balanced):
                model = GeneralPolicy(["a", "b", "c"])
                reference = deepcopy(model)
                sampler = BalancedReplaySampler(ids, 2, 4) if balanced else None
                loader = DataLoader(TensorDataset(*train, weights), batch_size=4, shuffle=not balanced,
                                    sampler=sampler, generator=torch.Generator().manual_seed(4))
                optimizer = torch.optim.Adam(reference.parameters(), lr=1e-3)
                for _ in range(3):
                    for x, y, tasks, w in loader:
                        optimizer.zero_grad(set_to_none=True)
                        loss = (w * (reference(x, tasks) - y).square().mean(dim=-1)).mean()
                        loss.backward()
                        optimizer.step()
                report = fit_bc(model, train, train, epochs=3, batch_size=4, learning_rate=1e-3, seed=4,
                                current_task_id=2, balanced_replay=balanced, sample_weights=weights, keep_last=True)
                self.assertEqual(report["actual_gradient_updates"], 9)
                self.assertEqual(report["total_sample_visits"], 30)
                if balanced:
                    self.assertEqual(report["sample_visits_per_epoch"], dict(current=5, replay=5))
                torch.testing.assert_close(model.state_dict(), reference.state_dict(), atol=0, rtol=0)

    def test_packed_heads_match_outputs_gradients_and_skip_absent_adam_updates(self):
        torch.manual_seed(8)
        model = StochasticGeneralPolicy(["a", "b", "c", "d"])
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        # The second batch drops head 1 after it has acquired momentum. The tail has only one head.
        batches = torch.tensor([3, 1, 3, 1, 0, 3, 0, 3, 3]).split(4)
        routes = _packed_routes(batches, torch.device("cpu"))
        for ids, route in zip(batches, routes, strict=True):
            x = torch.randn(len(ids), 39)
            reference = deepcopy(model)
            expected = reference.distribution(x, ids)
            actual = model.distribution(x, route)
            torch.testing.assert_close(actual, expected)
            optimizer.zero_grad(set_to_none=True)
            sum(t.sum() for t in expected).backward()
            sum(t.sum() for t in actual).backward()
            for param, ref in zip(model.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(param.grad, ref.grad)
            optimizer.step()
            for i in set(range(4)) - set(ids.tolist()):
                for name in ("mean_heads", "log_std_heads"):
                    head, previous = getattr(model, name)[i], getattr(reference, name)[i]
                    self.assertIsNone(head.weight.grad)
                    self.assertIsNone(head.bias.grad)
                    torch.testing.assert_close(head.state_dict(), previous.state_dict(), rtol=0, atol=0)

    def test_reject_invalid_head_ids_before_training(self):
        model = GeneralPolicy(["a", "b"])
        train = torch.zeros(4, 39), torch.zeros(4, 4), torch.zeros(4, dtype=torch.long)
        for ids in (torch.tensor([0, -1, 0, 0]), torch.tensor([0, 2, 0, 0]), torch.zeros(4), torch.arange(2)):
            with self.assertRaisesRegex(ValueError, "head ID"):
                fit_bc(model, train, (*train[:2], ids), epochs=1, batch_size=2, learning_rate=1e-3, seed=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_fit_with_cpu_data_and_unused_head(self):
        torch.manual_seed(11)
        model = GeneralPolicy(["a", "b", "c"]).cuda()
        unused = deepcopy(model.mean_heads[1].state_dict())
        ids = torch.tensor([0, 2] * 5 + [2])
        train = torch.randn(len(ids), 39), torch.rand(len(ids), 4), ids
        report = fit_bc(model, train, train, epochs=2, batch_size=5, learning_rate=1e-3, seed=0)
        self.assertEqual(report["actual_gradient_updates"], 6)
        self.assertEqual(report["total_sample_visits"], 22)
        torch.testing.assert_close(model.mean_heads[1].state_dict(), unused, rtol=0, atol=0)
        with torch.no_grad():
            mse = (model(train[0].cuda(), ids.cuda()) - train[1].cuda()).square().mean()
        self.assertAlmostEqual(mse.item(), report["validation_loss"], places=5)


if __name__ == "__main__":
    unittest.main()
