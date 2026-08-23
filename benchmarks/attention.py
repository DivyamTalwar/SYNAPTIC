"""Compare SYNAPTIC's manual and SDPA attention paths on local hardware."""

import argparse
import time

import torch

from synaptic import Config, MultiHeadAttention


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def profile(module, x, backend, iterations):
    for _ in range(10):
        module(x, backend=backend)
    synchronize(x.device)
    if x.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(x.device)

    started = time.perf_counter()
    with torch.inference_mode():
        for _ in range(iterations):
            module(x, backend=backend)
    synchronize(x.device)
    elapsed_ms = (time.perf_counter() - started) * 1000 / iterations
    peak_mb = (
        torch.cuda.max_memory_allocated(x.device) / 1024**2
        if x.device.type == "cuda"
        else None
    )
    return elapsed_ms, peak_mb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()

    device = torch.device(args.device)
    config = Config(
        hidden_dim=args.hidden_dim,
        num_heads=args.heads,
        max_seq_length=args.sequence_length,
        dropout=0.0,
    )
    module = MultiHeadAttention(config).eval().to(device)
    x = torch.randn(args.batch_size, args.sequence_length, args.hidden_dim, device=device)

    for backend in ("manual", "sdpa"):
        latency, peak = profile(module, x, backend, args.iterations)
        peak_text = f", peak_allocated={peak:.1f} MiB" if peak is not None else ""
        print(f"{backend}: {latency:.3f} ms/iteration{peak_text}")


if __name__ == "__main__":
    main()
