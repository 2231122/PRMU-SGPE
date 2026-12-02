from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fp32_retry_worker import TRIGGER, install_retry, validate_precision


class RetryTests(unittest.TestCase):
    def model(self, failure="half"):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([1.125], dtype=torch.float16))
                self.register_buffer("frequency", torch.tensor([1.123456789], dtype=torch.float32))
                self.register_buffer("half_buffer", torch.tensor([2.0], dtype=torch.float16))
                self._prmu_gated_edit_controller = SimpleNamespace(gates_by_module={"cached": 1})
                self.calls = []

            def forward(self, value):
                bad = failure == "always" or (failure == "half" and self.weight.dtype == torch.float16)
                return SimpleNamespace(logits=torch.tensor([float("inf") if bad else 1.0]))

            def generate(self, value):
                self.calls.append(self.weight.dtype)
                if failure == "other":
                    raise ValueError("not a numerical error")
                self(value)
                return value + 1

        model = Model()

        def check(module, inputs, output):
            if not torch.isfinite(output.logits).all():
                raise FloatingPointError(TRIGGER)

        model.register_forward_hook(check)
        return model

    def test_success_does_not_change_precision(self):
        import torch
        model, state = self.model("never"), {}
        install_retry(model, ["x"], state)
        self.assertEqual(model.generate(3), 4)
        self.assertEqual(model.calls, [torch.float16])
        self.assertEqual(state["nonfinite_retries"], 0)
        self.assertEqual(state["finite_forward_passes"], 1)

    def test_retry_restores_weights_and_mixed_buffer_dtypes(self):
        import torch
        model, state = self.model(), {}
        weight = model.weight.detach().clone()
        buffers = dict(model.named_buffers())
        install_retry(model, ["x"], state)
        self.assertEqual(model.generate(3), 4)
        self.assertEqual(model.calls, [torch.float16, torch.float32])
        self.assertEqual(state["finite_forward_passes"], 1)
        self.assertEqual(state["primary_finite_forward_passes"], 0)
        self.assertEqual(state["primary_error"], TRIGGER)
        self.assertTrue(torch.equal(model.weight, weight))
        self.assertEqual(model.weight.dtype, torch.float16)
        for name, value in model.named_buffers():
            self.assertIs(value, buffers[name])

    def test_failed_retry_still_raises_and_restores(self):
        import torch
        model, state = self.model("always"), {}
        install_retry(model, ["x"], state)
        with self.assertRaises(FloatingPointError):
            model.generate(3)
        self.assertEqual(model.calls, [torch.float16, torch.float32])
        self.assertEqual(model.weight.dtype, torch.float16)
        self.assertEqual(state["finite_forward_passes"], 0)

    def test_other_errors_are_not_retried(self):
        import torch
        model, state = self.model("other"), {}
        install_retry(model, ["x"], state)
        with self.assertRaises(ValueError):
            model.generate(3)
        self.assertEqual(model.calls, [torch.float16])

    def test_provenance_validation(self):
        validate_precision({"id": "old"}, None, None)
        row = dict(inference_dtype="float32", nonfinite_retries=1,
                   retry_policy_sha256="sha", primary_error=TRIGGER)
        validate_precision(row, {}, "sha")
        for policy, digest, bad in ((None, None, row), ({}, "wrong", row),
                                   ({}, "sha", {**row, "primary_error": None}),
                                   ({}, "sha", {**row, "nonfinite_retries": 2})):
            with self.assertRaises(ValueError):
                validate_precision(bad, policy, digest)


if __name__ == "__main__":
    unittest.main()
