"""Generate protected images with MAC mixed100."""
import argparse
import copy
import csv
import random
import time
from pathlib import Path


def positive(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return count


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--sd", required=True, help="Stable Diffusion 2.1 base directory in Diffusers format")
    parser.add_argument("--ddpm", required=True, help="Unconditional CelebA-HQ DDPM UNet directory")
    parser.add_argument("--clip", required=True, help="CLIP ViT-B/32 model and processor directory")
    parser.add_argument("--train-dir", type=Path, required=True, help="Clean surrogate training images")
    parser.add_argument("--protect-dir", type=Path, required=True, help="Images to protect together")
    parser.add_argument("--class-dir", type=Path, required=True, help="Class images for prior preservation")
    parser.add_argument("--output", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--vram-limit-gib", type=positive, default=None,
                        help="Limit the PyTorch CUDA allocator in GiB, e.g. 21 for a 24 GB card")
    parser.add_argument("--instance-prompt", default="a photo of sks person")
    parser.add_argument("--class-prompt", default="a photo of person")
    parser.add_argument("--rounds", type=positive, default=50, help="Outer iterations")
    parser.add_argument("--train-steps", type=positive, default=3, help="Steps per surrogate and main model update")
    parser.add_argument("--inner-steps", type=positive, default=6, help="Protection updates per outer iteration")
    parser.add_argument("--search-rounds", type=positive, default=50, help="Maximum search rounds per image")
    parser.add_argument("--save-every", type=positive, default=5, help="Checkpoint interval in outer iterations")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")
    return args


def image_paths(folder):
    if not folder.is_dir():
        raise ValueError(f"Input directory does not exist: {folder}")
    # Keep the directory order used to pair training examples and noise draws.
    paths = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in
             {".png", ".jpg", ".jpeg", ".webp"}]
    if not paths:
        raise ValueError(f"No supported images in {folder}")
    return paths


def load_images(paths):
    import torch
    from PIL import Image
    from torchvision import transforms

    preprocess = transforms.Compose([
        transforms.Resize(512, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(512), transforms.ToTensor(), transforms.Normalize([.5], [.5]),
    ])
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(preprocess(image.convert("RGB")))
    return torch.stack(images)


def save_images(folder, paths, images):
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=False)
    pixels = (images * 127.5 + 128).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    for index, (path, rgb) in enumerate(zip(paths, pixels)):
        Image.fromarray(rgb).save(folder / f"{index:03d}_{path.stem}.png")


def main():
    args = arguments()
    train_paths = image_paths(args.train_dir)
    protected_paths = image_paths(args.protect_dir)
    prior_paths = image_paths(args.class_dir)

    import numpy as np
    import torch
    from .attack import Protection
    from .diffusion import Diffusion
    from .prompt import guidance_prompt

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("MAC mixed100 requires a CUDA GPU with BF16 support.")
    device = torch.device("cuda", torch.cuda.current_device())
    if args.vram_limit_gib is not None:
        total = torch.cuda.get_device_properties(device).total_memory
        fraction = args.vram_limit_gib * 2**30 / total
        if fraction > 1:
            raise SystemExit("--vram-limit-gib exceeds the GPU's physical memory.")
        torch.cuda.set_per_process_memory_fraction(fraction, device)
        print(f"PyTorch allocator limit: {args.vram_limit_gib} GiB", flush=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    clean = load_images(train_paths)
    images = load_images(protected_paths).to(device)
    priors = load_images(prior_paths[:args.train_steps])
    diffusion = Diffusion(args.sd, device)
    prompt = guidance_prompt(min(protected_paths), args.clip, device)
    ids = diffusion.tokens([args.instance_prompt, args.class_prompt])
    guidance_ids = diffusion.tokens([prompt]).repeat(len(images), 1)
    print(f"Selecting timesteps for {len(images)} images on {torch.cuda.get_device_name()}...", flush=True)
    candidates = diffusion.search(images, args.instance_prompt, args.search_rounds)
    print("Candidates per image:", [len(ts) for ts in candidates], flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    protection = None
    run_allocated = run_reserved = 0
    with (args.output / "metrics.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["round", "step", "attack_loss", "perceptual_penalty", "filter_penalty",
                         "seconds", "peak_allocated_mib", "peak_reserved_mib"])
        for outer in range(1, args.rounds + 1):
            surrogate = copy.deepcopy(diffusion.models)
            diffusion.train_round(surrogate, clean, priors, ids, args.train_steps, 5e-7)
            embedding = surrogate[0](guidance_ids)[0].detach()
            surrogate[0].cpu()
            if protection is None:
                protection = Protection(images, args.ddpm)

            def objective(purified):
                return diffusion.attack_loss(surrogate[1], embedding, candidates, purified)

            for step in range(1, args.inner_steps + 1):
                torch.cuda.synchronize()
                # Include model loading, search and training in the run peaks.
                run_allocated = max(run_allocated, torch.cuda.max_memory_allocated())
                run_reserved = max(run_reserved, torch.cuda.max_memory_reserved())
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                protected, metrics = protection.step(objective)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                allocated = torch.cuda.max_memory_allocated() / 2**20
                reserved = torch.cuda.max_memory_reserved() / 2**20
                writer.writerow([outer, step, *metrics, seconds, allocated, reserved])
                stream.flush()
                print(f"Round {outer}/{args.rounds}, step {step}/{args.inner_steps} | "
                      f"loss {metrics[0]:.6f} | {seconds:.2f} s | {allocated / 1024:.2f} GiB", flush=True)
            del objective, surrogate, embedding
            diffusion.train_round(diffusion.models, protected, priors, ids, args.train_steps, 5e-7)
            for model in diffusion.models:
                model.cpu()
            if outer % args.save_every == 0 or outer == args.rounds:
                save_images(args.output / f"round-{outer:04d}", protected_paths, protected)
    run_allocated = max(run_allocated, torch.cuda.max_memory_allocated())
    run_reserved = max(run_reserved, torch.cuda.max_memory_reserved())
    print(f"Run peak: {run_allocated / 2**30:.2f} GiB allocated, {run_reserved / 2**30:.2f} GiB reserved")


if __name__ == "__main__":
    main()
