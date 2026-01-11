#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SDXL LoRA Inference for Replicate
==================================

This module provides inference capability for trained SDXL LoRA models.
It loads the base SDXL model and applies the trained LoRA weights.

Usage (via Cog):
    cog predict -i prompt="a photo of TOK in the forest"
"""

import os
import gc
import torch
from pathlib import Path
from typing import Optional, List

from cog import BasePredictor, Input, Path as CogPath
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
from safetensors.torch import load_file


# =============================================================================
# Configuration
# =============================================================================

WEIGHTS_DIR = Path("/weights")
DEFAULT_MODEL = "illustrious"

MODEL_URLS = {
    "pony": "https://civitai.com/api/download/models/290640",
    "illustrious": "https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0/resolve/main/Illustrious-XL-v0.1.safetensors",
    "noobai-eps": "https://huggingface.co/Laxhar/noobai-XL-1.1/resolve/main/NoobAI-XL-v1.1.safetensors",
    "animagine": "https://civitai.com/api/download/models/293564",
    "sdxl": "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors",
}


# =============================================================================
# Predictor Class
# =============================================================================

class Predictor(BasePredictor):
    """SDXL LoRA inference predictor"""

    def setup(self):
        """Load the base SDXL model"""
        self.pipe = None
        self.current_model = None
        self.current_lora = None

    def load_pipeline(self, model_name: str = DEFAULT_MODEL):
        """Load or switch the base model pipeline"""
        if self.current_model == model_name and self.pipe is not None:
            return

        # Clear existing pipeline
        if self.pipe is not None:
            del self.pipe
            gc.collect()
            torch.cuda.empty_cache()

        print(f"Loading base model: {model_name}")

        # Try to load from local cache first
        model_file = WEIGHTS_DIR / f"{model_name}.safetensors"

        if model_file.exists():
            # Load from single file
            self.pipe = StableDiffusionXLPipeline.from_single_file(
                str(model_file),
                torch_dtype=torch.float16,
                use_safetensors=True,
            )
        else:
            # Load from HuggingFace (fallback for SDXL base)
            if model_name == "sdxl":
                self.pipe = StableDiffusionXLPipeline.from_pretrained(
                    "stabilityai/stable-diffusion-xl-base-1.0",
                    torch_dtype=torch.float16,
                    use_safetensors=True,
                )
            else:
                raise FileNotFoundError(
                    f"Model not found: {model_file}. "
                    f"Please ensure the model is cached during training."
                )

        # Use efficient scheduler
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config
        )

        # Move to GPU
        self.pipe.to("cuda")

        # Enable memory optimizations
        self.pipe.enable_attention_slicing()

        self.current_model = model_name
        self.current_lora = None

    def load_lora(self, lora_path: Path, lora_scale: float = 1.0):
        """Load LoRA weights into the pipeline"""
        if self.current_lora == str(lora_path):
            return

        print(f"Loading LoRA: {lora_path}")

        # Load LoRA weights
        self.pipe.load_lora_weights(str(lora_path))

        # Fuse LoRA with scale
        self.pipe.fuse_lora(lora_scale=lora_scale)

        self.current_lora = str(lora_path)

    def predict(
        self,
        prompt: str = Input(
            description="Text prompt for image generation. Include your trigger word.",
            default="a photo of TOK"
        ),
        negative_prompt: str = Input(
            description="Negative prompt (what to avoid)",
            default="ugly, blurry, low quality, distorted"
        ),
        lora_weights: CogPath = Input(
            description="Path to trained LoRA weights (.safetensors)",
            default=None
        ),
        lora_scale: float = Input(
            description="LoRA strength/scale",
            default=1.0,
            ge=0.0,
            le=2.0
        ),
        base_model: str = Input(
            description="Base model (must match training)",
            choices=["pony", "illustrious", "noobai-eps", "animagine", "sdxl"],
            default="illustrious"
        ),
        width: int = Input(
            description="Output image width",
            default=1024,
            ge=512,
            le=2048
        ),
        height: int = Input(
            description="Output image height",
            default=1024,
            ge=512,
            le=2048
        ),
        num_inference_steps: int = Input(
            description="Number of denoising steps",
            default=30,
            ge=10,
            le=100
        ),
        guidance_scale: float = Input(
            description="CFG scale (how closely to follow prompt)",
            default=7.0,
            ge=1.0,
            le=20.0
        ),
        seed: int = Input(
            description="Random seed (0 = random)",
            default=0,
            ge=0
        ),
        num_outputs: int = Input(
            description="Number of images to generate",
            default=1,
            ge=1,
            le=4
        ),
    ) -> List[CogPath]:
        """Generate images using the trained LoRA"""

        # Load base model
        self.load_pipeline(base_model)

        # Load LoRA if provided
        if lora_weights is not None:
            self.load_lora(Path(lora_weights), lora_scale)

        # Set seed
        if seed == 0:
            seed = torch.randint(0, 2**32, (1,)).item()

        generator = torch.Generator(device="cuda").manual_seed(seed)

        print(f"Generating with seed: {seed}")
        print(f"Prompt: {prompt}")

        # Generate images
        images = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            num_images_per_prompt=num_outputs,
        ).images

        # Save outputs
        output_paths = []
        for i, image in enumerate(images):
            output_path = Path(f"/tmp/output_{i}.png")
            image.save(output_path)
            output_paths.append(CogPath(output_path))
            print(f"Saved: {output_path}")

        return output_paths


# =============================================================================
# CLI Entry Point (for local testing)
# =============================================================================

if __name__ == "__main__":
    print("This module is designed to be run via Cog:")
    print("  cog predict -i prompt='a photo of TOK'")
    print("")
    print("For local testing, you can import and use the Predictor class directly.")
