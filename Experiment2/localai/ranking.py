"""Rank passages by semantics with small, interpretable exact-term bonuses."""
from __future__ import annotations

import re
import numpy as np

STOP = set("and the for can what where from how are this which that with about paper does was".split())


def terms(text):
    return set(re.findall(r"[a-z0-9][a-z0-9-]{2,}", text.lower())) - STOP


def rank_paper(query, title, parts, cosine):
    # A query can be in a different language from the PDF. Never require overlap.
    words = terms(query)
    scores = cosine.copy()
    if words:
        scores += 0.013 * len(words & terms(title)) / len(words)
        for i, part in enumerate(parts):
            scores[i] += 0.015 * len(words & terms(part["text"])) / len(words)
    # Favor early explanations over incidental mentions in appendices/bibliographies.
    for i, part in enumerate(parts):
        scores[i] += 0.009 / np.sqrt(part["page"])
        text = part["text"]
        # Avoid promoting score tables, detached labels and bibliography entries
        # that mention a query but provide little explanatory prose.
        years = len(re.findall(r"\b(?:19|20)\d{2}[a-z]?\b", text))
        citations = len(re.findall(r"\[\d+\]", text))
        if ((years >= 2 and (text.count(",") >= 10 or citations >= 2))
                or text.count(",") >= 30 or text.lower().count("arxiv:") >= 2
                or (len(parts) > 1 and len(text) < 55)
                or (len(re.findall(r"\d", text)) > len(text) * 0.19)):
            scores[i] -= 0.035
    best = int(scores.argmax())
    # Let the first page contribute to document relevance; return the best
    # passage from any page. This limits accidental matches in long appendices.
    head = sorted(scores[:5], reverse=True)[:3]
    return best, 0.72 * scores[best] + 0.28 * np.mean(head)


# Expand ambiguous short labels before encoding them. Users can also supply
# arbitrary labels, e.g. "Medical imaging" or "数据库系统".
TOPICS = {
    "cv": "computer vision, image classification, visual features, image recognition, object detection and segmentation",
    "nlp": "natural language processing, language models, translation, text retrieval and question answering",
    "rl": "reinforcement learning, agents, policy gradients, rewards and decision making",
    "multimodal": "multimodal learning, joint vision and language, matching images with captions",
    "generative": "generative models, image synthesis, diffusion, variational autoencoders and adversarial networks",
    "embodied": "embodied intelligence, robotics, vision language action and robot manipulation",
}
ALIASES = {
    "计算机视觉": "cv", "自然语言处理": "nlp", "强化学习": "rl",
    "多模态学习": "multimodal", "多模态": "multimodal", "生成模型": "generative",
    "具身智能": "embodied", "generative models": "generative", "robotics": "embodied",
}


def topic_vectors(models, topics):
    # Average two descriptions for broad categories with distinct subfields.
    variants = {
        "cv": "computer vision and deep neural networks for image recognition",
        "nlp": "natural language processing, neural machine translation, attention mechanisms, sentence embeddings and text retrieval",
        "multimodal": "multimodal machine learning, language and vision models that learn from paired images and text",
    }
    keys = [ALIASES.get(t.lower(), t.lower()) for t in topics]
    prompts = ["Research on " + TOPICS.get(key, t) for key, t in zip(keys, topics)]
    extra = [i for i, key in enumerate(keys) if key in variants]
    prompts.extend("Research on " + variants[keys[i]] for i in extra)
    vectors = models.text(prompts, query=True)
    for i, v in zip(extra, vectors[len(topics):]):
        vectors[i] = 0.6 * vectors[i] + 0.4 * v
    return vectors[:len(topics)]


def classify(record, topics, vectors):
    # The first passages usually contain the title, abstract and introduction.
    head = np.stack([np.frombuffer(p[2], "<f4") for p in record.parts[:5]])
    weights = np.array([1, 1, 0.8, 0.5, 0.3])[:len(head)]
    scores = np.average(head @ vectors.T, axis=0, weights=weights)
    best = int(scores.argmax())
    return topics[best], float(scores[best])
