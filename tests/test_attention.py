import pytest
import torch

from synaptic import Config, MultiHeadAttention


def small_config() -> Config:
    return Config(
        vocab_size=32,
        hidden_dim=16,
        num_heads=4,
        num_layers=1,
        max_seq_length=16,
        dropout=0.0,
    )


@pytest.mark.parametrize("masked", [False, True])
def test_sdpa_matches_manual_reference(masked):
    torch.manual_seed(7)
    attention = MultiHeadAttention(small_config()).eval()
    x = torch.randn(2, 7, 16)
    mask = None
    if masked:
        mask = torch.ones(1, 1, 7, 7, dtype=torch.bool)
        mask[..., -1] = False

    manual = attention(x, mask=mask, backend="manual")
    sdpa = attention(x, mask=mask, backend="sdpa")

    torch.testing.assert_close(sdpa, manual, rtol=1e-5, atol=1e-6)


def test_invalid_attention_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("SYNAPTIC_ATTENTION_BACKEND", "unknown")
    with pytest.raises(ValueError, match="must be"):
        MultiHeadAttention(small_config())
