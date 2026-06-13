from typing import Any, Dict, List, Optional
import requests
import json
import os

from agent.image_gen_provider import (
    DEFAULT_ASPECT_RATIO,
    ImageGenProvider,
    error_response,
    resolve_aspect_ratio,
    save_b64_image,
    success_response,
)

class OpenRouterImageGenProvider(ImageGenProvider):
    @property
    def name(self) -> str:
        # Stable id used in image_gen.provider config. Lowercase, no spaces.
        return "openrouter"

    @property
    def display_name(self) -> str:
        # Human label shown in `hermes tools`. Defaults to name.title() if omitted.
        return "OpenRouter"

    def is_available(self) -> bool:
        # Return False if credentials or deps are missing.
        if not os.environ.get("OPENROUTER_API_KEY"):
            return False
        try:
            pass
        except ImportError:
            return False
        return True

    def list_models(self) -> List[Dict[str, Any]]:
        # Catalog shown in `hermes tools` model picker.
        return [
            {
                "id": "google/gemini-3.1-flash-image-preview",
                "display": "Google: Nano Banana 2 (Gemini 3.1 Flash Image Preview)",
                "speed": "~3-12s",
                "strengths": "Pro-level visual quality at Flash speed",
                "price": "$0.50/$3 per 1M tokens (in/out)",
            },
            {
                "id": "bytedance-seed/seedream-4.5",
                "display": "ByteDance Seed: Seedream 4.5",
                "speed": "19.89s",
                "strengths": "Enhanced editing and small-text rendering",
                "price": "$0.04/image",
            },
            {
                "id": "openai/gpt-5.4-image-2",
                "display": "OpenAI: GPT-5.4 Image 2",
                "speed": "~1.46s",
                "strengths": "Industry standard, built upon GPT-5.4",
                "price": "$8/$15 per 1M tokens (in/out)",
            },
            {
                "id": "x-ai/grok-imagine-image-quality",
                "display": "xAI: Grok Imagine Image Quality",
                "speed": "~1.46s",
                "strengths": "High Fidelity, photorealistic outputs at 1K or 2K",
                "price": "$0.05/image",
            },
        ]

    def default_model(self) -> Optional[str]:
        return "google/gemini-3.1-flash-image-preview"

    def get_setup_schema(self) -> Dict[str, Any]:
        # Metadata for the `hermes tools` picker — keys to prompt for at setup.
        return {
            "name": "OpenRouter",
            "badge": "paid",        # optional; shown as a short tag in the picker
            "tag": "Text-to-image via OpenRouter API (OpenAI compatible)",
            "env_vars": [
                {
                    "key": "OPENROUTER_API_KEY",
                    "prompt": "Your OpenRouter API Key",
                    "url": "https://openrouter.ai/settings",
                },
            ],
        }

    def generate(
        self,
        prompt: str,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        prompt = (prompt or "").strip()
        aspect_ratio = resolve_aspect_ratio(aspect_ratio)

        if not prompt:
            return error_response(
                error="Prompt is required",
                error_type="invalid_input",
                provider=self.name,
                prompt="",
                aspect_ratio=aspect_ratio,
            )

        model_id = kwargs.get("model") or self.default_model() or "black-forest-labs/flux-schnell"

        try:
            url = "https://openrouter.ai/api/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                "HTTP-Referer": "https://hermes-agent.nousresearch.com/",
                "X-Title": "Hermes Agent",
                "Content-Type": "application/json",
            }
            payload = {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "modalities": ["image"]
            }

            response = requests.post(url, headers=headers, data=json.dumps(payload))
            response.raise_for_status()
            data = response.json()

            if data and "choices" in data and len(data["choices"]) > 0:
                message_obj = data["choices"][0].get("message", {})
                images = message_obj.get("images", [])
                
                if images:
                    # Get the first image generated
                    image_obj = images[0]
                    image_url = image_obj.get("image_url", {}).get("url") # Base64 data URL

                    if image_url and "base64," in image_url:
                        # Extract only the base64 part for save_b64_image
                        base64_data = image_url.split("base64,")[1]
                        path = save_b64_image(
                            base64_data,
                            prefix=self.name,
                            extension="png",
                        )
                        image = str(path)
                    elif image_url:
                        # If it's just a URL and not base64 (unlikely based on instructions but safe to check)
                        image = image_url
                    else:
                        image = "No image_url found in the response"

                    return success_response(
                        image=image,
                        model=model_id,
                        prompt=prompt,
                        aspect_ratio=aspect_ratio,
                        provider=self.name,
                    )
                else:
                    return error_response(
                        error="The API returned choices but no images were found",
                        error_type="api_error",
                        provider=self.name,
                        model=model_id,
                        prompt=prompt,
                        aspect_ratio=aspect_ratio,
                    )
            else:
                return error_response(
                    error="The API returned an empty choices list",
                    error_type="api_error",
                    provider=self.name,
                    model=model_id,
                    prompt=prompt,
                    aspect_ratio=aspect_ratio,
                )

        except Exception as exc:
            return error_response(
                error=str(exc),
                error_type=type(exc).__name__,
                provider=self.name,
                model=model_id,
                prompt=prompt,
                aspect_ratio=aspect_ratio,
            )

def register(ctx) -> None:
    """Plugin entry point — called once at load time."""
    ctx.register_image_gen_provider(OpenRouterImageGenProvider())
