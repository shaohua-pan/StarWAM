"""Regression tests for StarWAM evaluation metrics."""

import torch

from starwam.training.metrics import evaluate_batch


class _ZeroActionPolicy:
    def infer_action(
        self,
        input_image: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        *,
        action_horizon: int,
        **kwargs,
    ) -> torch.Tensor:
        del context, context_mask, kwargs
        return torch.zeros(
            input_image.shape[0],
            action_horizon,
            3,
            device=input_image.device,
        )


def test_evaluate_batch_slices_padding_mask_to_action_horizon() -> None:
    action = torch.tensor(
        [[
            [1.0, 1.0, 1.0],
            [100.0, 100.0, 100.0],
            [200.0, 200.0, 200.0],
            [300.0, 300.0, 300.0],
        ]]
    )
    batch = {
        "video": torch.zeros(1, 3, 2, 4, 4),
        "action": action,
        "action_is_pad": torch.tensor([[False, True, True, True]]),
        "context": torch.zeros(1, 2, 5),
        "context_mask": torch.ones(1, 2, dtype=torch.bool),
    }

    metrics = evaluate_batch(_ZeroActionPolicy(), batch, action_horizon=2)

    assert metrics["action_mse"] == 1.0
