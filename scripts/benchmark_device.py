"""Measure forward and backward throughput for a small CNN on CPU or MPS."""

import argparse
from time import perf_counter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    if min(args.batch_size, args.image_size, args.warmup, args.steps) < 1:
        parser.error("batch size, image size, warmup, and steps must be positive")

    import torch
    from torch import nn

    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable in this PyTorch environment")

    # Seed and create the same float32 model and batch on the CPU for both runs.
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
        nn.ReLU(),
    ).to(args.device)
    images = torch.randn(args.batch_size, 3, args.image_size, args.image_size)
    images = images.to(args.device)

    def forward_backward() -> torch.Tensor:
        model.zero_grad(set_to_none=True)
        loss = model(images).square().mean()
        loss.backward()
        return loss

    for _ in range(args.warmup):
        forward_backward()
    if args.device == "mps":
        torch.mps.synchronize()

    start = perf_counter()
    for _ in range(args.steps):
        loss = forward_backward()
    if args.device == "mps":
        torch.mps.synchronize()
    elapsed = perf_counter() - start

    if not torch.isfinite(loss).item():
        raise RuntimeError(f"Non-finite loss on {args.device}")
    for name, parameter in model.named_parameters():
        gradient = parameter.grad
        if gradient is None or not torch.isfinite(gradient).all().item():
            raise RuntimeError(f"Missing or non-finite gradient for {name}")

    print(f"torch={torch.__version__} device={images.device} dtype={images.dtype}")
    print(f"input_shape={tuple(images.shape)} cpu_threads={torch.get_num_threads()}")
    print(f"warmup={args.warmup} steps={args.steps} elapsed_s={elapsed:.4f}")
    print(f"forward_backward_images_per_s={args.batch_size * args.steps / elapsed:.2f}")


if __name__ == "__main__":
    main()
