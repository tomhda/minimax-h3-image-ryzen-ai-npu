"""Encode a source image for latent img2img with the original H3 VAE."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from common import clock, duration, load_config, read_json, save_json


def specialize_encoder(encoder, causal_conv):
    """Keep only the current frame of a causal convolution for still images."""
    count = 0
    for layer in encoder.modules():
        if not isinstance(layer, causal_conv) or layer.kernel_size[0] == 1:
            continue
        # There is only one input frame. The preceding temporal planes are
        # constant zeros. Leave spatial padding and all strides unchanged.
        if layer.temporal_padding != layer.kernel_size[0] - 1 or layer.dilation[0] != 1:
            raise ValueError("Unsupported temporal padding in the H3 VAE")
        layer.weight = torch.nn.Parameter(layer.weight[:, :, -1:].contiguous(), requires_grad=False)
        layer.kernel_size = (1, *layer.kernel_size[1:])
        layer.temporal_padding = 0
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--threads", required=True, type=int)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    item = read_json(args.out / "item.json")
    start = clock()
    size = item["canvas_width"], item["canvas_height"]
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    original = image.size
    if original != size:
        image = ImageOps.fit(image, size, method=Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float().div_(255)
    pixels.sub_(torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
    pixels.div_(torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image import (
        AutoencoderKLMiniMaxH3Image, MiniMaxH3ImageCausalConv3d,
    )

    folder = load_config(args.config)["model_path"] / "vae_diffusers"
    vae = AutoencoderKLMiniMaxH3Image.from_pretrained(str(folder), torch_dtype=torch.float32,
                                                       local_files_only=True).eval()
    with torch.inference_mode():
        specialized = specialize_encoder(vae.encoder, MiniMaxH3ImageCausalConv3d) if args.fast else 0
        latent = vae.encode(pixels).latent_dist.mode()
        mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1)
        std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1)
        latent = (latent - mean) / std
    expected = (1, 24, item["latent_height"], item["latent_width"])
    if latent.shape != expected or not torch.isfinite(latent).all():
        raise RuntimeError("Invalid source latent")
    np.save(args.out / "initial.npy", latent.numpy())
    save_json(args.out / "encode_log.json", {"status": "complete", "source_size": original,
                                            "canvas_size": size, "single_frame_convs": specialized,
                                            **duration(start)})


if __name__ == "__main__":
    main()
