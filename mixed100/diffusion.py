"""Stable Diffusion conditioning, timestep search and alternating updates."""
import torch
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from transformers import AutoTokenizer, CLIPTextModel


class Diffusion:
    def __init__(self, checkpoint, device):
        self.device = device
        self.models = (
            CLIPTextModel.from_pretrained(checkpoint, subfolder="text_encoder"),
            UNet2DConditionModel.from_pretrained(checkpoint, subfolder="unet"),
        )
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, subfolder="tokenizer", use_fast=False)
        self.scheduler = DDPMScheduler.from_pretrained(checkpoint, subfolder="scheduler")
        self.vae = AutoencoderKL.from_pretrained(checkpoint, subfolder="vae")
        self.vae.to(device, dtype=torch.bfloat16).eval().requires_grad_(False)
        self.count = self.scheduler.config.num_train_timesteps

    def tokens(self, texts):
        return self.tokenizer(
            texts, truncation=True, padding="max_length",
            max_length=self.tokenizer.model_max_length, return_tensors="pt",
        ).input_ids.to(self.device)

    def posterior(self, pixels):
        return self.vae.encode(pixels.to(self.device, dtype=torch.bfloat16)).latent_dist

    def draw(self, posterior):
        z = posterior.sample() * self.vae.config.scaling_factor
        return z, torch.randn_like(z)

    def denoising_loss(self, unet, embedding, z, noise, times):
        noisy = self.scheduler.add_noise(z, noise, times)
        prediction = unet(noisy, times, embedding).sample
        kind = self.scheduler.config.prediction_type
        if kind == "epsilon":
            target = noise
        elif kind == "v_prediction":
            target = self.scheduler.get_velocity(z, noise, times)
        else:
            raise ValueError(f"Unsupported scheduler prediction type: {kind}")
        return (prediction.float() - target.float()).square().flatten(1).mean(1)

    def search(self, images, instance_prompt, rounds):
        """Keep high-sensitivity timesteps, sampling each probe independently."""
        encoder, unet = self.models
        for model in (encoder, unet):
            model.to(self.device, dtype=torch.bfloat16).requires_grad_(False).eval()
        embedding = encoder(self.tokens([instance_prompt]))[0]
        all_steps = torch.arange(self.count)
        device_steps = all_steps.to(self.device)

        def probe(current, posterior, candidates, selected=None):
            z, noise = self.draw(posterior)
            choosing = selected is None
            if choosing:
                selected = candidates[torch.randint(len(candidates), (1,))].item()
            t = device_steps[selected:selected + 1]
            loss = self.denoising_loss(unet, embedding, z, noise, t)
            # The final draw uses the strongest timestep and frees the VAE graph.
            gradient, = torch.autograd.grad(loss.sum(), current, retain_graph=choosing)
            return selected, gradient

        result = []
        for original in images.split(1):
            current = original.detach()
            keep = torch.ones(self.count, dtype=torch.bool)
            candidates = all_steps
            for _ in range(rounds):
                if len(candidates) <= 100:
                    break
                current.requires_grad_(True)
                posterior = self.posterior(current)
                sampled, scores = [], []
                for _ in range(5):
                    t, gradient = probe(current, posterior, candidates)
                    sampled.append(t)
                    scores.append(gradient.abs().sum())
                scores = torch.stack(scores).tolist()
                weak = sampled[scores.index(min(scores))]
                strong = sampled[scores.index(max(scores))]
                left = min(max(0, weak - 20), self.count - 40)
                keep[left:left + 40] = False
                candidates = all_steps[keep]
                _, gradient = probe(current, posterior, candidates, strong)
                with torch.no_grad():
                    proposal = current + .005 * gradient.sign()
                    delta = (proposal - original).clamp(-16 / 255, 16 / 255)
                    current = (original + delta).clamp(-1, 1)
            result.append(candidates)
        for model in self.models:
            model.cpu()
        return result

    def train_round(self, models, images, priors, ids, steps, learning_rate):
        """Update one model pair on an instance and a class example per step."""
        encoder, unet = models
        for module in models:
            module.to(self.device, dtype=torch.bfloat16).train().requires_grad_(True)
        parameters = [*unet.parameters(), *encoder.parameters()]
        optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=.01)
        for i in range(steps):
            with torch.no_grad():
                instance = images[i % len(images)].to(self.device, dtype=torch.bfloat16)
                prior = priors[i % len(priors)].to(self.device, dtype=torch.bfloat16)
                z, noise = self.draw(self.posterior(torch.stack([instance, prior])))
                times = torch.randint(self.count, (len(z),), device=self.device)
            loss = self.denoising_loss(unet, encoder(ids)[0], z, noise, times).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for module in models:
            module.requires_grad_(False).eval()

    def attack_loss(self, unet, embedding, candidates, purified):
        z, noise = self.draw(self.posterior(purified))
        times = torch.cat([ts[torch.randint(len(ts), (1,))] for ts in candidates])
        return self.denoising_loss(unet, embedding, z, noise, times.to(self.device))
