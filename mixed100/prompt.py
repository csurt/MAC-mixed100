"""Compute the text conditioning for the protected batch once per run."""
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


# The top candidate from each group is used. Terms with fixed wording in
# the prompt template do not require a CLIP forward pass.
CANDIDATES = {
    "subject": ["woman", "man"],
    "hair": ["black hair", "dark brown hair", "light brown hair", "blonde hair",
             "light blonde hair", "red hair"],
    "texture": ["detailed hair", "messy hair", "curly hair", "straight hair"],
    "gaze": ["direct gaze", "looking straight at camera", "looking to the left",
             "looking to the right", "looking down"],
    "expression": ["neutral expression", "smiling", "serious expression",
                   "slightly smiling", "sad expression"],
    "face": ["detailed facial features", "high cheekbones", "sharp jawline",
             "soft facial features"],
    "skin": ["light complexion", "medium complexion", "dark complexion",
             "detailed skin texture", "smooth skin"],
    "eyes": ["blue eyes", "light blue eyes", "green eyes", "brown eyes",
             "detailed eyes", "large eyes"],
    "lips": ["detailed lips", "full lips", "thin lips"],
    "background": ["neutral background", "studio background", "simple background"],
    "shot": ["portrait", "bust shot", "close-up face", "full body"],
    "style": ["photorealistic", "studio shot", "high-resolution", "high detail",
              "realistic skin tones"],
}


@torch.no_grad()
def guidance_prompt(image_path, checkpoint, device):
    # Model loading must not change the random stream used for timestep search.
    with torch.random.fork_rng(devices=[]):
        model = CLIPModel.from_pretrained(checkpoint).eval().to(device)
        processor = CLIPProcessor.from_pretrained(checkpoint)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    top = {}
    for key, words in CANDIDATES.items():
        batch = processor(text=words, images=image, return_tensors="pt", padding=True).to(device)
        result = model(**batch)
        visual = torch.nn.functional.normalize(result.image_embeds)
        text = torch.nn.functional.normalize(result.text_embeds)
        top[key] = words[(visual @ text.T).argmax().item()]

    # These strings are tokenized literally by the SD text encoder.
    return ", ".join([
        top["subject"].capitalize(), "(ethnicity:1.15)", "(age:1.15)",
        top["hair"], f"({top['texture']}:1.15)", "(body type:1.15)", top["gaze"],
        "(expression:1.15)", top["expression"], "(facial features:1.15)",
        top["face"], top["skin"], top["eyes"], "(detailed eyes:1.15)",
        f"({top['lips']}:1.15)", top["background"], "(lighting:1.15)",
        top["shot"], top["style"],
    ])
