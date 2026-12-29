# MAC · mixed100

MAC generates protected images for research on resistance to diffusion-based personalization after purification. This repository contains the **mixed100** implementation for one NVIDIA GPU.

## Running on a 24 GB GPU

This configuration targets a single **GeForce RTX 4090 (24 GB)**. We tested four 512 × 512 images on an RTX PRO 6000 Blackwell. We have not tested a physical RTX 4090.

- **GPU memory:** PyTorch peaked at **17.52 GiB allocated** and **20.66 GiB reserved** over two outer iterations, including model loading and training, with a 21 GiB allocator limit.
- **Runtime:** The second protection update took **35.6 seconds** for the four-image batch in a separate run without the allocator limit.

Set the allocator option before starting Python, then add `--vram-limit-gib 21` to the [run command](#run). This leaves headroom for the CUDA context and driver allocations outside PyTorch. If other applications are using the same GPU, start with fewer protection images.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
```

To reproduce the short memory test, use `--vram-limit-gib 21 --search-rounds 1 --rounds 2 --inner-steps 2`.

## How mixed100 works

The purifier adds noise at timestep 99 of a 1,000-level linear DDPM schedule. It executes all 100 reverse steps in FP32 and records image states and clipping decisions in pinned CPU memory. During backpropagation it recomputes the frozen UNet in FP16 at each state. Per-image scaling helps preserve small gradients. The image gradient and diffusion arithmetic stay in FP32. The resulting first-order derivative is approximate.

Seven Triton filter stages learn separate spatial weights at each pixel. The clean image provides fixed guidance throughout. An outer loop alternates between training a surrogate, updating the filters and image modifier, and updating the persistent model.

## Installation

The tested environment uses Linux, Python 3.10, PyTorch 2.9.1 with CUDA 12.8, and an NVIDIA RTX PRO 6000 Blackwell. The training path requires CUDA, BF16 support and Triton. Use a fresh environment. Run these commands in the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m mixed100 --help
```

## Inputs

Supply local checkpoint directories and image folders. No weights or photographs are bundled.

| Argument | Contents |
| --- | --- |
| `--sd` | Stable Diffusion 2.1 Base in Diffusers format with `text_encoder/`, `tokenizer/`, `unet/`, `scheduler/` and `vae/` |
| `--ddpm` | CelebA-HQ 256 unconditional DDPM in Diffusers `UNet2DModel` format, with `config.json` and weights directly in this directory |
| `--clip` | CLIP ViT-B/32 with Hugging Face model, tokenizer and processor files |
| `--train-dir` | Clean images of one subject for surrogate training |
| `--protect-dir` | A separate set of images of the same subject to protect |
| `--class-dir` | Prior-preservation images matching the class prompt, e.g. photos of people |
| `--output` | New or empty destination for images and metrics |

LPIPS uses VGG-16. On first use, torchvision may download its pretrained VGG-16 weights. For offline use, populate the Torch Hub checkpoint cache with `vgg16-397923af.pth` first.

Use flat image folders with PNG, JPEG or WebP files. Images are resized, center-cropped to 512 × 512 and converted to RGB. Start with four training and four protection images. The protection set is processed as a single batch, so its size affects GPU and host memory. Class images are read from disk, with one used per training step. The code preserves directory enumeration order for pairing samples with noise draws. The first protection image in filename order determines the shared CLIP guidance prompt.

## Run

Adjust the paths to match your local files.

```bash
python -m mixed100 \
  --sd models/sd21-base \
  --ddpm models/ddpm-celebahq-256 \
  --clip models/clip-vit-base-patch32 \
  --train-dir data/subject/set_A \
  --protect-dir data/subject/set_B \
  --class-dir data/class-person \
  --output outputs/subject
```

For a short integration check, append `--search-rounds 1 --rounds 1 --inner-steps 2` and choose an empty output directory. Each purification still uses all 100 steps in both directions.

The defaults use up to 50 timestep-search rounds per image, 50 outer iterations, three training steps for each model update and six protection updates per iteration. The text encoder and conditional UNet train in BF16 with AdamW at 5e-7. The filter and modifier use Adam at 0.05 and 0.008 respectively. Each filter has its own gradient clipping group. Seed 42 is the default. Atomic accumulation in the GPU kernels can introduce small run-to-run differences.

## Outputs and interpretation

- `round-0005/`, `round-0010/`, … contain the evaluated protected PNGs. The final round is always written. The numeric prefix keeps filenames distinct. The saved batch is the one evaluated before the last optimizer update of that round.
- `metrics.csv` records one row per protection update. Timings and peak GPU memory cover that update only. The final console line also reports peak allocated and reserved memory across the entire run, including training. The perceptual term includes the training threshold, scale and LPIPS normalization convention. It is not a standard evaluation LPIPS score.

These logs track optimization. Measuring downstream protection requires a separate personalization and evaluation experiment. The timestep search uses a bounded perturbation internally. The exported images have a soft perceptual penalty and no hard pixel-budget guarantee.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests use synthetic inputs and a small denoiser. The Triton test requires CUDA. The tests do not download checkpoints.

## Acknowledgements

The method builds on the research ideas in [Anti-DreamBooth](https://github.com/VinAIResearch/Anti-DreamBooth), [SimAC](https://arxiv.org/abs/2312.07865) and [DiffBreak](https://github.com/andrekassis/DiffBreak). The implementation uses PyTorch, Triton, Hugging Face Diffusers and Transformers, Kornia and LPIPS. Obtain external checkpoints and datasets under their respective terms.

We used GPT-6.3 Astra to help optimize GPU memory use and runtime.

## License

This code is available under the [MIT License](LICENSE).
