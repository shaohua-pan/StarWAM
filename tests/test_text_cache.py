import torch

from starwam.data.lerobot import load_text_cache, save_text_cache


def test_save_text_cache_preserves_valid_tokens_after_interior_padding(tmp_path):
    context = torch.arange(5 * 3, dtype=torch.float32).reshape(5, 3)
    mask = torch.tensor([True, False, True, False, False])
    path = tmp_path / "sparse.pt"

    save_text_cache(path, context, mask, "prompt", "task")
    restored, restored_mask = load_text_cache(path, text_len=5, text_dim=3)

    assert torch.equal(restored_mask, mask)
    assert torch.equal(restored[0], context[0].to(torch.float32))
    assert torch.equal(restored[1], context[1].to(torch.float32))
    assert torch.equal(restored[2], context[2].to(torch.float32))


def test_save_text_cache_still_trims_contiguous_padding(tmp_path):
    context = torch.randn(5, 3)
    mask = torch.tensor([True, True, False, False, False])
    path = tmp_path / "prefix.pt"

    save_text_cache(path, context, mask, "prompt", "task")
    payload = torch.load(path, map_location="cpu", weights_only=False)

    assert payload["context"].shape == (2, 3)
    assert payload["mask"].tolist() == [True, True]
