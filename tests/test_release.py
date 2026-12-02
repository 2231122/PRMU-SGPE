import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from fixed_sgpe import configure
from run import validate_predictions


class ReleaseTests(unittest.TestCase):
    def model(self):
        import torch
        c = SimpleNamespace(deltas={"layer": torch.tensor([2.0])}, prompt_modalities=["text", "visual"])
        c._compute_gates = lambda name, hidden: torch.tensor([.2, .3])
        return SimpleNamespace(_prmu_gated_edit_controller=c)

    def test_fixed_visual_gate_preserves_text_gate(self):
        import torch
        model = self.model()
        original = model._prmu_gated_edit_controller.deltas["layer"]
        configure(model, 1.8, True)
        c = model._prmu_gated_edit_controller
        self.assertTrue(torch.equal(c._compute_gates("layer", torch.zeros(2, 1)), torch.tensor([.2, 1.])))
        self.assertTrue(torch.equal(c.deltas["layer"], original * 1.8))
        self.assertEqual(original.item(), 2.0)
        with self.assertRaises(ValueError):
            configure(model, 1.8, True)

    def test_text_retains_calibrated_gate(self):
        import torch
        model = self.model()
        compute = model._prmu_gated_edit_controller._compute_gates
        configure(model, 1.5, False)
        self.assertIs(model._prmu_gated_edit_controller._compute_gates, compute)
        self.assertTrue(torch.equal(model._prmu_gated_edit_controller.deltas["layer"], torch.tensor([3.])))

    def test_reject_invalid_multiplier(self):
        for multiplier in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                configure(self.model(), multiplier, False)

    def test_reject_unchecked_or_wrong_configuration(self):
        cfg = {"text_multiplier": 1.5, "visual_multiplier": 1.8}
        good = {"finite_forward_passes": 1, "multiplier": 1.8, "visual_gate_open": True}
        validate_predictions([good], "mu", "visual", cfg)
        for update in ({"finite_forward_passes": 0}, {"multiplier": 1.5}, {"visual_gate_open": False}):
            with self.assertRaises(ValueError):
                validate_predictions([{**good, **update}], "mu", "visual", cfg)


if __name__ == "__main__":
    unittest.main()
