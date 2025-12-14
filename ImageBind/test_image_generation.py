"""
Requirements:
  pip install torch diffusers transformers accelerate safetensors --upgrade

This script:
 - Loads a Stable Diffusion pipeline from Hugging Face (v1-5 in this example)
 - Projects an arbitrary embedding (e.g. ImageBind output) to the text-embedding shape
 - Calls the pipeline with `prompt_embeds` + `negative_prompt_embeds` for guidance
"""

import torch
from torch import nn
from diffusers import StableDiffusionPipeline
from transformers import CLIPTokenizer, CLIPTextModel
import numpy as np
from imagebind import data
import torch
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType

device = "cuda" if torch.cuda.is_available() else "cpu"

model = imagebind_model.imagebind_huge(pretrained=True)
model.eval()
model.to(device)

audio_paths=[".assets/dog_audio.wav", ".assets/car_audio.wav", ".assets/bird_audio.wav"]

inputs = {
    ModalityType.AUDIO: data.load_and_transform_audio_data(audio_paths, device),
}


with torch.no_grad():
    embeddings = model(inputs)


# ----------------------------
# 1) Load Stable Diffusion
# ----------------------------
model_id = "runwayml/stable-diffusion-v1-5"  # change if you prefer another model
pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
pipe = pipe.to(device)
pipe.set_progress_bar_config(disable=None)

# convenience handles
tokenizer: CLIPTokenizer = pipe.tokenizer
text_encoder: CLIPTextModel = pipe.text_encoder
max_length = tokenizer.model_max_length         # usually 77
hidden_size = text_encoder.config.hidden_size  # usually 768

# ----------------------------
# 2) Example input embedding
# ----------------------------
# Suppose `imagebind_emb` is the embedding you have (1D numpy or torch tensor)
# e.g., imagebind_emb.shape -> (EB,) or (1, EB)
# For demonstration we'll create a random vector; replace with your real embedding.
# imagebind_emb = np.random.randn(1, 1024).astype(np.float32)  # e.g., 1024-d ImageBind vector
# imagebind_emb = torch.from_numpy(imagebind_emb).to(device)   # shape (1, EB)

imagebind_emb = embeddings[ModalityType.AUDIO]  # shape (B, EB)
breakpoint()

# ----------------------------
# 3) A mapper to convert embedding -> prompt_embeds
# ----------------------------
class EmbeddingToPromptMapper(nn.Module):
    def __init__(self, in_dim: int, out_tokens: int, out_dim: int):
        super().__init__()
        self.out_tokens = out_tokens
        self.out_dim = out_dim
        # map input embedding to flattened (out_tokens * out_dim)
        self.linear = nn.Linear(in_dim, out_tokens * out_dim)
        # optional: small MLP
        self.mlp = nn.Sequential(
            nn.ReLU(),
            nn.Linear(out_tokens * out_dim, out_tokens * out_dim)
        )

    def forward(self, x):
        # x: (B, in_dim)
        B = x.shape[0]
        flat = self.linear(x)              # -> (B, out_tokens * out_dim)
        flat = self.mlp(flat)
        emb = flat.view(B, self.out_tokens, self.out_dim)  # -> (B, out_tokens, out_dim)
        return emb

# instantiate mapper
in_dim = imagebind_emb.shape[1]  # e.g., 1024
mapper = EmbeddingToPromptMapper(in_dim=in_dim, out_tokens=max_length, out_dim=hidden_size).to(device)

# NOTE: mapper is randomly initialized. For best results you should train this mapper
# so that pipeline.text_encoder(text) ≈ mapper(imagebind_emb) for matching (text,image) or (imagebind_emb,image) pairs.

# ----------------------------
# 4) Convert embedding -> prompt_embeds
# ----------------------------
with torch.no_grad():
    prompt_embeds = mapper(imagebind_emb)  # shape (B, max_length, hidden_size)

# ----------------------------
# 5) Build unconditional (negative) embeddings for classifier-free guidance
# ----------------------------
# We create a negative prompt embedding using an empty string (or a negative prompt string).
# This uses the model's text encoder so shapes + dtype match exactly.
def get_negative_prompt_embeds(negative_prompt: str, batch_size: int):
    tokens = tokenizer(
        [negative_prompt] * batch_size,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        neg_emb = text_encoder(**tokens).last_hidden_state  # (B, max_length, hidden_size)
    return neg_emb

batch_size = prompt_embeds.shape[0]
negative_prompt = ""  # can replace with a textual negative prompt
negative_embeds = get_negative_prompt_embeds(negative_prompt, batch_size)

# ----------------------------
# 6) Generate images with the pipeline
# ----------------------------
# When using guidance_scale > 1.0, pass both prompt_embeds and negative_prompt_embeds.
generator = torch.Generator(device=device).manual_seed(42)

result = pipe(
    prompt_embeds=prompt_embeds.to(pipe.unet.dtype),       # cast to same dtype as unet
    negative_prompt_embeds=negative_embeds.to(pipe.unet.dtype),
    guidance_scale=7.5,
    num_inference_steps=30,
    output_type="pil",   # "pil" or "numpy"
    generator=generator,
)

images = result.images  # list of PIL images (length == batch_size)
# Save the first image
images[0].save("generated_from_embedding.png")
print("Saved generated_from_embedding.png")