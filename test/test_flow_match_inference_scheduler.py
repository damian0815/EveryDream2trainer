"""Custom-schedule support on the inference flow-match scheduler (bd EveryDream2trainer-1qe).

diffusers' ``retrieve_timesteps()`` decides whether a scheduler accepts a custom
``sigmas``/``timesteps`` schedule by looking for those *parameter names* in
``set_timesteps``' signature. A ``**kwargs`` catch-all reads as "unsupported", so
the first Z-Image sample run died before its first denoising step with
"does not support custom sigmas schedules" — Z-Image computes its own sigma
schedule, and every Turbo-style recipe does.

These checks are the contract that introspection enforces, plus the behaviour
that must survive the rename (dynamic shifting still gets its ``mu``).
"""
import inspect
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.flow_match_model import (  # noqa: E402
    SDPipelineInferenceFlowMatchEulerDiscreteScheduler,
)

BASE_CONFIG = {
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "use_dynamic_shifting": False,
}


def _scheduler(**overrides) -> SDPipelineInferenceFlowMatchEulerDiscreteScheduler:
    return SDPipelineInferenceFlowMatchEulerDiscreteScheduler(**{**BASE_CONFIG, **overrides})


class TestSetTimestepsSignature(unittest.TestCase):
    def test_custom_schedule_params_are_named(self):
        params = inspect.signature(
            SDPipelineInferenceFlowMatchEulerDiscreteScheduler.set_timesteps).parameters
        for name in ("sigmas", "timesteps", "mu"):
            self.assertIn(name, params,
                          msg=f"retrieve_timesteps() drops {name} without a named parameter")

    def test_kwargs_passthrough_is_kept(self):
        """Flux-style callers pass extra scheduler args (seq_len); the catch-all has
        to stay so those keep reaching the parent."""
        params = inspect.signature(
            SDPipelineInferenceFlowMatchEulerDiscreteScheduler.set_timesteps).parameters
        self.assertTrue(any(p.kind is inspect.Parameter.VAR_KEYWORD
                            for p in params.values()))


class TestSetTimestepsBehaviour(unittest.TestCase):
    def test_custom_sigmas_are_honoured(self):
        sched = _scheduler()
        sigmas = [1.0, 0.75, 0.5, 0.25, 0.0]
        sched.set_timesteps(sigmas=sigmas, device=torch.device("cpu"))
        self.assertEqual([float(t) for t in sched.timesteps],
                         [1000.0, 750.0, 500.0, 250.0, 0.0])
        # diffusers appends the terminal zero sigma to the requested schedule.
        self.assertEqual([round(float(s), 4) for s in sched.sigmas], sigmas + [0.0])

    def test_custom_timesteps_are_honoured(self):
        sched = _scheduler()
        sched.set_timesteps(timesteps=[900, 600, 300], device=torch.device("cpu"))
        self.assertEqual([int(t) for t in sched.timesteps], [900, 600, 300])

    def test_step_count_still_works(self):
        sched = _scheduler()
        sched.set_timesteps(num_inference_steps=9, device=torch.device("cpu"))
        self.assertEqual(len(sched.timesteps), 9)

    def test_dynamic_shifting_still_injects_mu(self):
        """The rename moved mu from kwargs into a parameter — the shift default
        must still be supplied, or the parent raises for missing mu."""
        sched = _scheduler(use_dynamic_shifting=True, shift=2.0)
        sched.set_timesteps(num_inference_steps=9, device=torch.device("cpu"))
        self.assertEqual(len(sched.timesteps), 9)


if __name__ == "__main__":
    unittest.main()
