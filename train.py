#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SDXL LoRA Trainer for Replicate
================================

Adapted from hollowstrawberry/kohya-colab Lora_Trainer_XL.ipynb
for deployment on Replicate.com

This module provides the training interface for SDXL LoRA models
using kohya-ss sd-scripts.

Usage (via Cog):
    cog train -i input_images=@dataset.zip -i trigger_word="TOK"
"""

import os
import re
import sys
import shutil
import subprocess
import zipfile
import tempfile
from pathlib import Path
from typing import Optional, Iterator

import toml
from cog import BaseModel, Input, Path as CogPath


# =============================================================================
# Configuration Constants
# =============================================================================

# Directories
ROOT_DIR = Path("/src")
WEIGHTS_DIR = Path("/weights")
OUTPUT_DIR = Path("/output")
DATASET_DIR = Path("/dataset")
KOHYA_DIR = Path("/sd-scripts")

# Training script
TRAIN_NETWORK_SCRIPT = KOHYA_DIR / "sdxl_train_network.py"

# Model URLs (from lora_trainer_xl.py)
MODEL_URLS = {
    "pony": "https://civitai.com/api/download/models/290640",
    "illustrious": "https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0/resolve/main/Illustrious-XL-v0.1.safetensors",
    "noobai-eps": "https://huggingface.co/Laxhar/noobai-XL-1.1/resolve/main/NoobAI-XL-v1.1.safetensors",
    "noobai-vpred": "https://huggingface.co/Laxhar/noobai-XL-Vpred-1.0/resolve/main/NoobAI-XL-Vpred-v1.0.safetensors",
    "noobai": "https://huggingface.co/Laxhar/noobai-XL-Vpred-1.0/resolve/main/noobaiXLVpredv10_v10.safetensors",
    "animagine": "https://civitai.com/api/download/models/293564",
    "sdxl": "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors",
    "custom": None,  # Placeholder for custom URL
}

VAE_URL = "https://huggingface.co/stabilityai/sdxl-vae/resolve/main/sdxl_vae.safetensors"

# V-Pred models
VPRED_MODELS = ["noobai-vpred", "noobai"]

# V-Pred URL patterns (for auto-detection from custom URLs)
VPRED_URL_PATTERNS = [
    r"vpred",
    r"v-pred",
    r"v_pred",
    r"noobai.*vpred",
]

# Supported resolutions
RESOLUTIONS = [512, 768, 1024, 1536, 2048]

# Optimizers with recommended args (from lora_trainer_xl.py)
OPTIMIZER_ARGS = {
    "AdamW8bit": ["weight_decay=0.1", "betas=[0.9,0.99]"],
    "Prodigy": ["decouple=True", "weight_decay=0.01", "betas=[0.9,0.999]", "d_coef=2", "use_bias_correction=True", "safeguard_warmup=True"],
    "AdaFactor": ["scale_parameter=False", "relative_step=False", "warmup_init=False"],
    "Came": ["weight_decay=0.04"],
    "DAdaptation": [],
    "DadaptAdam": [],
    "DadaptLion": [],
    "AdamW": [],
    "Lion": [],
    "SGDNesterov": [],
}


# =============================================================================
# Training Output Model
# =============================================================================

class TrainingOutput(BaseModel):
    """Output model for training results"""
    weights: CogPath


# =============================================================================
# Helper Functions
# =============================================================================

def download_file(url: str, destination: Path, description: str = "file") -> bool:
    """Download a file using aria2c"""
    print(f"Downloading {description}...")
    destination.parent.mkdir(parents=True, exist_ok=True)

    result = subprocess.run([
        "aria2c", url,
        "--console-log-level=warn",
        "-c", "-s", "16", "-x", "16", "-k", "10M",
        "-d", str(destination.parent),
        "-o", destination.name
    ], capture_output=True, text=True)

    if result.returncode != 0:
        print(f"Download failed: {result.stderr}")
        return False

    return destination.exists()


def extract_dataset(zip_path: Path, extract_to: Path) -> int:
    """Extract dataset zip and return image count"""
    extract_to.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(extract_to)

    # Count images
    supported_types = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    images = list(extract_to.rglob("*"))
    image_count = sum(1 for f in images if f.suffix.lower() in supported_types)

    return image_count


def validate_dataset(dataset_dir: Path, caption_extension: str = ".txt") -> dict:
    """Validate dataset and return statistics"""
    supported_types = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

    images = []
    captions = []

    for f in dataset_dir.iterdir():
        if f.suffix.lower() in supported_types:
            images.append(f)
        elif f.suffix.lower() == caption_extension:
            captions.append(f)

    return {
        "image_count": len(images),
        "caption_count": len(captions),
        "has_captions": len(captions) > 0,
    }


def create_training_config(
    output_name: str,
    model_file: Path,
    vae_file: Path,
    output_dir: Path,
    # Network args
    unet_lr: float,
    text_encoder_lr: float,
    network_dim: int,
    network_alpha: int,
    network_module: str = "networks.lora",
    network_args: list = None,
    # Optimizer args
    optimizer: str = "Prodigy",
    optimizer_args: list = None,
    lr_scheduler: str = "cosine",
    lr_scheduler_num_cycles: int = 3,
    lr_warmup_steps: int = 0,
    # Training args
    max_train_epochs: int = None,
    max_train_steps: int = None,
    train_batch_size: int = 4,
    gradient_accumulation_steps: int = 1,
    resolution: int = 1024,
    mixed_precision: str = "fp16",
    cache_latents: bool = True,
    # Loss args
    min_snr_gamma: float = None,
    noise_offset: float = None,
    multinoise: bool = True,
    vpred: bool = False,
    # Save args
    save_every_n_epochs: int = 2,
    save_last_n_epochs: int = 5,
) -> dict:
    """Create training configuration dict (TOML format)"""

    # Handle optimizer-specific settings
    actual_optimizer = optimizer
    actual_optimizer_args = optimizer_args or OPTIMIZER_ARGS.get(optimizer, [])

    if optimizer == "Came":
        actual_optimizer = "LoraEasyCustomOptimizer.came.CAME"

    config = {
        "network_arguments": {
            "unet_lr": unet_lr,
            "text_encoder_lr": text_encoder_lr,
            "network_dim": network_dim,
            "network_alpha": network_alpha,
            "network_module": network_module,
            "network_train_unet_only": text_encoder_lr == 0,
        },
        "optimizer_arguments": {
            "learning_rate": unet_lr,
            "lr_scheduler": lr_scheduler,
            "lr_scheduler_num_cycles": lr_scheduler_num_cycles if lr_scheduler == "cosine_with_restarts" else None,
            "lr_warmup_steps": lr_warmup_steps if lr_scheduler not in ("cosine", "constant") else None,
            "optimizer_type": actual_optimizer,
            "optimizer_args": actual_optimizer_args if actual_optimizer_args else None,
            "loss_type": "l2",
            "max_grad_norm": 1.0,
        },
        "training_arguments": {
            "lowram": True,
            "pretrained_model_name_or_path": str(model_file),
            "vae": str(vae_file),
            "max_train_steps": max_train_steps,
            "max_train_epochs": max_train_epochs,
            "train_batch_size": train_batch_size,
            "seed": 42,
            "max_token_length": 225,
            "sdpa": True,
            "min_snr_gamma": min_snr_gamma,
            "noise_offset": noise_offset,
            "no_half_vae": True,
            "gradient_checkpointing": True,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "max_data_loader_n_workers": 1,
            "persistent_data_loader_workers": True,
            "mixed_precision": mixed_precision,
            "full_fp16": mixed_precision == "fp16",
            "cache_latents": cache_latents,
            "cache_latents_to_disk": cache_latents,
            "min_timestep": 0,
            "max_timestep": 1000,
            "prior_loss_weight": 1.0,
            "multires_noise_iterations": 6 if multinoise else None,
            "multires_noise_discount": 0.3 if multinoise else None,
            "v_parameterization": vpred or None,
            "scale_v_pred_loss_like_noise_pred": vpred or None,
            "zero_terminal_snr": vpred or None,
        },
        "saving_arguments": {
            "save_precision": "fp16",
            "save_model_as": "safetensors",
            "save_every_n_epochs": save_every_n_epochs,
            "save_last_n_epochs": save_last_n_epochs,
            "output_name": output_name,
            "output_dir": str(output_dir),
            "logging_dir": str(output_dir / "logs"),
        }
    }

    # Add network_args if present (for LoCon)
    if network_args:
        config["network_arguments"]["network_args"] = network_args

    # Clean up None values
    for section in config:
        if isinstance(config[section], dict):
            config[section] = {k: v for k, v in config[section].items() if v is not None}

    return config


def create_dataset_config(
    images_folder: Path,
    num_repeats: int,
    resolution: int,
    shuffle_caption: bool,
    keep_tokens: int,
    caption_extension: str,
    flip_aug: bool = False,
    class_tokens: str = None,
) -> dict:
    """Create dataset configuration dict (TOML format)"""
    return {
        "general": {
            "resolution": resolution,
            "shuffle_caption": shuffle_caption,
            "keep_tokens": keep_tokens,
            "flip_aug": flip_aug,
            "caption_extension": caption_extension,
            "enable_bucket": True,
            "bucket_no_upscale": False,
            "bucket_reso_steps": 64,
            "min_bucket_reso": 256,
            "max_bucket_reso": 4096,
        },
        "datasets": [
            {
                "subsets": [
                    {
                        "num_repeats": num_repeats,
                        "image_dir": str(images_folder),
                        "class_tokens": class_tokens,
                    }
                ]
            }
        ]
    }


def detect_vpred_from_url(url: str) -> bool:
    """Auto-detect V-Pred model from URL patterns."""
    url_lower = url.lower()
    for pattern in VPRED_URL_PATTERNS:
        if re.search(pattern, url_lower):
            return True
    return False


# =============================================================================
# Main Training Function
# =============================================================================

def train(
    # Required inputs
    input_images: CogPath = Input(
        description="Zip file of training images. Include .txt files with same name for captions."
    ),
    trigger_word: str = Input(
        description="Trigger word for LoRA activation (placed at start of captions)",
        default="TOK"
    ),

    # Model selection
    base_model: str = Input(
        description="Base SDXL model: pony, illustrious, noobai, noobai-eps, noobai-vpred, animagine, sdxl, or custom (with custom_model_url)",
        default="illustrious"
    ),
    custom_model_url: str = Input(
        description="Custom model URL from CivitAI or HuggingFace (required if base_model='custom')",
        default=""
    ),
    is_vpred: bool = Input(
        description="Mark custom model as V-Prediction model (auto-detected from URL if not set)",
        default=False
    ),

    # Processing
    resolution: int = Input(
        description="Training resolution (512, 768, 1024, 1536, or 2048)",
        default=1024,
        ge=512,
        le=2048
    ),
    shuffle_tags: bool = Input(
        description="Shuffle caption tags during training (recommended for styles, not for characters)",
        default=False
    ),
    keep_tokens: int = Input(
        description="Number of tokens to keep at start (for trigger word)",
        default=1,
        ge=0,
        le=10
    ),
    flip_aug: bool = Input(
        description="Enable horizontal flip augmentation (disable for asymmetric subjects like characters)",
        default=False
    ),

    # Training steps
    num_repeats: int = Input(
        description="Dataset repeats per epoch. Target: image_count * repeats * epochs ~ 3500",
        default=10,
        ge=1,
        le=100
    ),
    epochs: int = Input(
        description="Number of training epochs",
        default=10,
        ge=1,
        le=100
    ),
    training_steps: int = Input(
        description="Max training steps (overrides epochs if set, 0 = use epochs)",
        default=0,
        ge=0,
        le=20000
    ),
    save_every_n_epochs: int = Input(
        description="Save checkpoint every N epochs",
        default=2,
        ge=1,
        le=50
    ),
    save_last_n_epochs: int = Input(
        description="Keep only last N epoch checkpoints",
        default=5,
        ge=1,
        le=50
    ),

    # Learning rates
    unet_lr: float = Input(
        description="UNet learning rate (1.0 for Prodigy/DAdaptation, 0.0005 for AdamW)",
        default=1.0,
        ge=1e-6,
        le=10.0
    ),
    text_encoder_lr: float = Input(
        description="Text encoder learning rate (0 = train UNet only, recommended for styles)",
        default=1.0,
        ge=0,
        le=10.0
    ),
    lr_scheduler: str = Input(
        description="Learning rate scheduler: constant, cosine, cosine_with_restarts, polynomial",
        default="cosine"
    ),
    lr_scheduler_num: int = Input(
        description="LR scheduler cycles (for cosine_with_restarts) or power (for polynomial)",
        default=3,
        ge=1,
        le=10
    ),
    lr_warmup_ratio: float = Input(
        description="LR warmup ratio (0-0.2)",
        default=0.05,
        ge=0,
        le=0.2
    ),

    # Loss settings
    min_snr_gamma: float = Input(
        description="Min SNR gamma (0 = disabled, 5 recommended)",
        default=5.0,
        ge=0,
        le=20
    ),
    noise_offset: float = Input(
        description="Noise offset for better contrast (0.05-0.1 recommended)",
        default=0.1,
        ge=0,
        le=0.5
    ),
    multinoise: bool = Input(
        description="Enable multinoise for better color balance",
        default=True
    ),

    # Network structure
    lora_type: str = Input(
        description="LoRA type: lora (characters/concepts) or locon (styles)",
        default="lora"
    ),
    network_dim: int = Input(
        description="Network dimension (16 for concepts, 32 for characters, 64 for styles)",
        default=32,
        ge=1,
        le=128
    ),
    network_alpha: int = Input(
        description="Network alpha (usually half of network_dim)",
        default=16,
        ge=1,
        le=128
    ),
    conv_dim: int = Input(
        description="Conv dimension for LoCon (styles)",
        default=32,
        ge=1,
        le=128
    ),
    conv_alpha: int = Input(
        description="Conv alpha for LoCon",
        default=16,
        ge=1,
        le=128
    ),

    # Training settings
    batch_size: int = Input(
        description="Training batch size (higher = faster but more memory)",
        default=4,
        ge=1,
        le=16
    ),
    gradient_accumulation_steps: int = Input(
        description="Gradient accumulation steps (effective batch = batch_size * this)",
        default=1,
        ge=1,
        le=8
    ),
    optimizer: str = Input(
        description="Optimizer: Prodigy (recommended), DAdaptation, AdamW8bit, AdamW, Lion",
        default="Prodigy"
    ),
    precision: str = Input(
        description="Training precision: fp16 or bf16",
        default="fp16"
    ),
    cache_latents: bool = Input(
        description="Cache latents to disk (uses less memory but adds files)",
        default=True
    ),
    clip_skip: int = Input(
        description="CLIP skip layers (1 for SDXL, 2 for some anime models)",
        default=1,
        ge=1,
        le=4
    ),

) -> TrainingOutput:
    """
    Train an SDXL LoRA model.

    Upload a zip file containing training images. For custom captions,
    include .txt files with the same name as each image (e.g., img1.jpg -> img1.txt).

    Returns the trained LoRA weights as a safetensors file.
    """

    print("=" * 60)
    print("SDXL LoRA Trainer")
    print("=" * 60)

    # Setup directories
    for d in [WEIGHTS_DIR, OUTPUT_DIR, DATASET_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # Extract dataset
    print(f"\n[1/5] Extracting dataset...")
    image_count = extract_dataset(Path(input_images), DATASET_DIR)
    print(f"Found {image_count} images")

    # Validate dataset
    stats = validate_dataset(DATASET_DIR)
    print(f"Images: {stats['image_count']}, Captions: {stats['caption_count']}")

    if stats['image_count'] == 0:
        raise ValueError("No images found in dataset!")

    # Determine caption extension
    caption_extension = ".txt" if stats['has_captions'] else ""

    # Download model
    print(f"\n[2/5] Downloading base model ({base_model})...")

    # Handle custom model URL
    if base_model == "custom":
        if not custom_model_url:
            raise ValueError("custom_model_url is required when base_model='custom'")
        model_url = custom_model_url
        # Create filename from URL
        url_filename = custom_model_url.split("/")[-1].split("?")[0]
        if not url_filename.endswith(".safetensors"):
            url_filename = "custom_model.safetensors"
        model_file = WEIGHTS_DIR / url_filename
        print(f"Using custom model: {custom_model_url}")
    else:
        model_url = MODEL_URLS[base_model]
        model_file = WEIGHTS_DIR / f"{base_model}.safetensors"

    if not model_file.exists():
        if not download_file(model_url, model_file, f"{base_model} model"):
            raise RuntimeError(f"Failed to download model: {base_model}")
    else:
        print(f"Model already cached: {model_file}")

    # Download VAE
    vae_file = WEIGHTS_DIR / "sdxl_vae.safetensors"
    if not vae_file.exists():
        if not download_file(VAE_URL, vae_file, "SDXL VAE"):
            raise RuntimeError("Failed to download VAE")
    else:
        print(f"VAE already cached: {vae_file}")

    # Calculate training parameters
    print(f"\n[3/5] Configuring training...")

    # Determine if vpred model
    vpred = base_model in VPRED_MODELS or is_vpred
    # Auto-detect vpred from custom URL if not explicitly set
    if base_model == "custom" and not is_vpred and custom_model_url:
        vpred = detect_vpred_from_url(custom_model_url)
        if vpred:
            print(f"Auto-detected V-Pred model from URL")

    # Handle Prodigy/DAdaptation optimizer - they use their own LR
    actual_unet_lr = unet_lr
    actual_te_lr = text_encoder_lr
    actual_network_alpha = network_alpha

    # For adaptive optimizers, use provided LRs directly (should be 1.0)
    # The optimizer handles LR internally
    if optimizer in ["Prodigy", "DAdaptation", "DadaptAdam", "DadaptLion"]:
        # These optimizers work best with alpha = dim
        actual_network_alpha = network_dim
        print(f"Using {optimizer}: alpha = dim = {network_dim}")

    # Calculate steps
    steps_per_epoch = (stats['image_count'] * num_repeats) / batch_size
    total_epochs = epochs
    max_steps = training_steps if training_steps > 0 else None
    max_epochs = None if max_steps else total_epochs

    if max_steps:
        estimated_epochs = int(max_steps / steps_per_epoch)
        print(f"Training for {max_steps} steps (~{estimated_epochs} epochs)")
    else:
        total_steps = int(total_epochs * steps_per_epoch)
        print(f"Training for {total_epochs} epochs (~{total_steps} steps)")

    # Calculate warmup steps
    total_training_steps = max_steps or int(total_epochs * steps_per_epoch)
    lr_warmup_steps = int(total_training_steps * lr_warmup_ratio)

    # Network args for LoCon
    network_module = "networks.lora"
    network_args = None
    if lora_type.lower() == "locon":
        network_args = [f"conv_dim={conv_dim}", f"conv_alpha={conv_alpha}"]
        print(f"LoCon mode: conv_dim={conv_dim}, conv_alpha={conv_alpha}")

    # Create output name
    output_name = f"lora_{trigger_word.replace(' ', '_')}"

    # Create training config
    training_config = create_training_config(
        output_name=output_name,
        model_file=model_file,
        vae_file=vae_file,
        output_dir=OUTPUT_DIR,
        unet_lr=actual_unet_lr,
        text_encoder_lr=actual_te_lr,
        network_dim=network_dim,
        network_alpha=actual_network_alpha,
        network_module=network_module,
        network_args=network_args,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        lr_scheduler_num_cycles=lr_scheduler_num,
        lr_warmup_steps=lr_warmup_steps,
        max_train_epochs=max_epochs,
        max_train_steps=max_steps,
        train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        resolution=resolution,
        mixed_precision=precision,
        cache_latents=cache_latents,
        min_snr_gamma=min_snr_gamma if min_snr_gamma > 0 else None,
        noise_offset=noise_offset if noise_offset > 0 else None,
        multinoise=multinoise,
        vpred=vpred,
        save_every_n_epochs=save_every_n_epochs,
        save_last_n_epochs=save_last_n_epochs,
    )

    # Create dataset config
    dataset_config = create_dataset_config(
        images_folder=DATASET_DIR,
        num_repeats=num_repeats,
        resolution=resolution,
        shuffle_caption=shuffle_tags and stats['has_captions'],
        keep_tokens=keep_tokens,
        caption_extension=caption_extension,
        flip_aug=flip_aug,
        class_tokens=trigger_word if not stats['has_captions'] else None,
    )

    # Write config files
    config_dir = OUTPUT_DIR / "config"
    config_dir.mkdir(exist_ok=True)

    training_config_file = config_dir / "training_config.toml"
    dataset_config_file = config_dir / "dataset_config.toml"

    with open(training_config_file, "w") as f:
        toml.dump(training_config, f)
    print(f"Training config: {training_config_file}")

    with open(dataset_config_file, "w") as f:
        toml.dump(dataset_config, f)
    print(f"Dataset config: {dataset_config_file}")

    # Run training
    print(f"\n[4/5] Starting training...")
    print("-" * 40)

    cmd = [
        sys.executable, str(TRAIN_NETWORK_SCRIPT),
        f"--config_file={training_config_file}",
        f"--dataset_config={dataset_config_file}",
    ]

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=str(KOHYA_DIR),
    )

    # Stream output
    for line in iter(process.stdout.readline, ''):
        print(line, end='')

    process.wait()

    if process.returncode != 0:
        raise RuntimeError(f"Training failed with exit code {process.returncode}")

    print("-" * 40)

    # Find output file
    print(f"\n[5/5] Collecting output...")

    # Find the latest safetensors file
    output_files = list(OUTPUT_DIR.glob("*.safetensors"))
    if not output_files:
        raise RuntimeError("No output file found!")

    # Get the last epoch file
    output_files.sort(key=lambda x: x.stat().st_mtime)
    final_output = output_files[-1]

    print(f"Training complete!")
    print(f"Output: {final_output}")

    return TrainingOutput(weights=CogPath(final_output))


# =============================================================================
# CLI Entry Point (for local testing)
# =============================================================================

if __name__ == "__main__":
    print("This module is designed to be run via Cog:")
    print("  cog train -i input_images=@dataset.zip -i trigger_word='TOK'")
    print("")
    print("For local testing, use the train_cli.py script instead.")
