import unittest
import torch
from optimizer.optimizers import EveryDreamOptimizer


def _make_optimizer():
    params = [torch.nn.Parameter(torch.ones(3)), torch.nn.Parameter(torch.ones(2))]
    return torch.optim.AdamW(params, lr=0.1)


class TestOptimizerStateSummary(unittest.TestCase):
    def test_fresh_optimizer_has_no_state(self):
        with_state, total, norm = EveryDreamOptimizer._summarize_optimizer_state(_make_optimizer())
        self.assertEqual((with_state, total, norm), (0, 2, 0.0))

    def test_stepped_state_survives_state_dict_round_trip(self):
        source = _make_optimizer()
        for p in source.param_groups[0]["params"]:
            p.grad = torch.full_like(p, 0.5)
        source.step()
        target = _make_optimizer()
        target.load_state_dict(source.state_dict())
        with_state, total, norm = EveryDreamOptimizer._summarize_optimizer_state(target)
        self.assertEqual((with_state, total), (2, 2))
        self.assertGreater(norm, 0.0)


if __name__ == "__main__":
    unittest.main()
