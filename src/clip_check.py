"""Zero-shot checks with CLIP, shared by exterior.py, interior.py and photo_check.py.

CLIP measures how well a photo matches a sentence. We give it several sentences, such as
a "good" and a "bad" one, and ask which fits better. The result is a rough signal, not a
measurement.
"""

from functools import lru_cache

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image


@lru_cache(maxsize=1)
def _load(model_name: str, pretrained: str):
    """Load once and reuse. The first run downloads the model."""
    model, _, transform = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    model.eval()
    return model, transform, open_clip.get_tokenizer(model_name)


def match_sentences(image: np.ndarray, sentences: list[str], config: dict) -> list[float]:
    """Return how well the photo fits each sentence. The numbers add up to 1."""
    model, transform, tokenizer = _load(config["clip"]["model"], config["clip"]["pretrained"])
    photo = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        image_vector = model.encode_image(transform(photo).unsqueeze(0), normalize=True)
        text_vectors = model.encode_text(tokenizer(sentences), normalize=True)
        match = (model.logit_scale.exp() * image_vector @ text_vectors.T).softmax(dim=-1)
    return match[0].tolist()


def condition_score(image: np.ndarray, good: str, bad: str, config: dict) -> float:
    """Return 0-100: how much better the photo fits `good` than `bad`."""
    return 100 * match_sentences(image, [good, bad], config)[0]
