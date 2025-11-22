"""Service for image generation."""
import io
import base64
import logging
import requests
from io import BytesIO
from pathlib import Path
from typing import Optional
from PIL import Image
import openai

logger = logging.getLogger(__name__)


class ImageService:
    """Handles image generation via OpenAI or Stable Diffusion."""

    def __init__(self, use_stable_diffusion: bool = False, img_size: str = "1024x1024"):
        self.use_stable_diffusion = use_stable_diffusion
        self.img_size = img_size
        self.client = openai.OpenAI() if not use_stable_diffusion else None
        self._sd_pipe = None

    def _get_stable_diffusion_pipe(self):
        """Lazy load Stable Diffusion pipeline."""
        if self._sd_pipe is None:
            logger.info("Loading Stable Diffusion XL model...")
            try:
                from diffusers import DiffusionPipeline
                import torch

                self._sd_pipe = DiffusionPipeline.from_pretrained(
                    "stabilityai/stable-diffusion-xl-base-1.0",
                    torch_dtype=torch.float16,
                    use_safetensors=True,
                    variant="fp16"
                )
                self._sd_pipe.to("cuda")
                logger.info("Stable Diffusion XL loaded")
            except Exception as e:
                logger.error(f"Error loading Stable Diffusion: {e}")
                raise

        return self._sd_pipe

    def generate(
        self,
        prompt: str,
        output_path: str,
        model: str = "gpt-image-1",
        quality: str = "high",
        style: str = "vivid"
    ) -> Optional[str]:
        """
        Generate an image and save to disk.

        Args:
            prompt: Text prompt for image generation
            output_path: Where to save the image
            model: OpenAI model to use (if not using SD)
            quality: Image quality (OpenAI only)
            style: Image style (OpenAI only)

        Returns:
            Path to saved image, or None if failed
        """
        try:
            if self.use_stable_diffusion:
                image = self._generate_stable_diffusion(prompt)
            else:
                image = self._generate_openai(prompt, model, quality, style)

            if image is None:
                return None

            # Save image at specified size
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(output_path)

            logger.info(f"Saved image to {output_path}")
            return str(output_path)

        except Exception as e:
            logger.error(f"Error generating image: {e}")
            return None

    def _generate_stable_diffusion(self, prompt: str) -> Optional[Image.Image]:
        """Generate image using Stable Diffusion."""
        try:
            pipe = self._get_stable_diffusion_pipe()
            # Parse image size
            width, height = map(int, self.img_size.split('x'))
            result = pipe(prompt=prompt, height=height, width=width)
            return result.images[0]
        except Exception as e:
            logger.error(f"Stable Diffusion generation failed: {e}")
            return None

    def _generate_openai(
        self,
        prompt: str,
        model: str,
        quality: str,
        style: str
    ) -> Optional[Image.Image]:
        """Generate image using OpenAI API."""
        try:
            kwargs = {
                'model': model,
                'prompt': prompt,
                'size': self.img_size,
                'n': 1
            }

            # Add quality/style only for DALL-E models
            if model.startswith("dall-e"):
                kwargs['quality'] = quality
                kwargs['style'] = style

            response = self.client.images.generate(**kwargs)

            # Handle different response formats
            if model == "gpt-image-1":
                # Base64 encoded
                image_bytes = base64.b64decode(response.data[0].b64_json)
                return Image.open(BytesIO(image_bytes))
            else:
                # URL
                image_url = response.data[0].url
                image_response = requests.get(image_url)
                return Image.open(io.BytesIO(image_response.content))

        except Exception as e:
            logger.error(f"OpenAI image generation failed: {e}")
            return None
