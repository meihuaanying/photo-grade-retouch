#!/usr/bin/env python3
"""Verified upstream model pins (revision + exact byte size + cryptographic digest).

All revisions and digests below were verified against upstream repositories and release assets:
- Hugging Face commit SHAs and LFS SHA-256 OIDs match local model files byte-for-byte.
- MediaPipe .task/.tflite hashes match official Google Cloud Storage objects (x-goog-hash + full GET).
- Big-LaMa matches the official Sanster/models release asset MD5 and size.
"""
from __future__ import annotations

from typing import Any

MEDIAPIPE_MODELS: dict[str, dict[str, Any]] = {
    "face_landmarker.task": {
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "size": 3758596,
        "sha256": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    },
    "pose_landmarker_lite.task": {
        "url": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "size": 5777746,
        "sha256": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    },
    "selfie_multiclass_256x256.tflite": {
        "url": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite",
        "size": 16371837,
        "sha256": "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0",
    },
    "hair_segmenter.tflite": {
        "url": "https://storage.googleapis.com/mediapipe-models/image_segmenter/hair_segmenter/float32/1/hair_segmenter.tflite",
        "size": 781618,
        "sha256": "2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84",
    },
}

GROUNDING_DINO: dict[str, Any] = {
    "repo": "IDEA-Research/grounding-dino-tiny",
    "revision": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
    "folder": "grounding-dino-tiny",
    "files": {
        "added_tokens.json": (82, "909e96cb32d92ce728a01bc99850cbba26196d74115c17ebeb019275412588f2"),
        "config.json": (1644, "eec82c5ab66e16df12a9a212e68ac011779927c2536cf9078658e35d85f0c67a"),
        "preprocessor_config.json": (457, "8454179ba95e2ad22947835aad7b45862a601fc0055ab88bf1ee70892d3aea60"),
        "special_tokens_map.json": (125, "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3"),
        "tokenizer.json": (711396, "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
        "tokenizer_config.json": (1237, "d40ab645b68211910b9170d22433d43186a6ec8ee6fd10ba170524b25bf4fb56"),
        "vocab.txt": (231508, "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"),
        "model.safetensors": (689359096, "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"),
    },
}

SAM21: dict[str, Any] = {
    "repo": "facebook/sam2.1-hiera-base-plus",
    "revision": "b7320756a13354e7530a63935656d35b2f91a290",
    "folder": "sam2.1-hiera-base-plus",
    "files": {
        "config.json": (5705, "8e24a93b6a40d4dad86eaec383ce7b4044f37ec6360136460f5ff2ce55f87390"),
        "preprocessor_config.json": (683, "6ebf229ee259368ce4a8d4f2fe893a72b053023710853e257253939e601f583d"),
        "processor_config.json": (95, "f8a68e865cfad115c1c2763f3d93eca7b1c622da06da2a9273eb437fb2389b6d"),
        "video_preprocessor_config.json": (705, "9fccfe5f464ec38c2f236d0e6a68e95511c80c22132fc2fa4b9f7b65f24fad95"),
        "model.safetensors": (323476296, "2012733a0de5d03efd1bba550a2847c4551be9ef2e0d497c83074df66189f780"),
    },
}

HF_MODELS = [GROUNDING_DINO, SAM21]

LAMA_MODEL: dict[str, Any] = {
    "filename": "big-lama.pt",
    "url": "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
    "fallback_urls": [
        "https://hf-mirror.com/spaces/aryadytm/remove-photo-object/resolve/f00f2d12ada635f5f30f18ed74200ea89dd26631/assets/big-lama.pt"
    ],
    "size": 205669692,
    "md5": "e3aa4aaa15225a33ec84f9f4bc47e500",
}

# Official public test images from google-ai-edge/mediapipe (Apache-2.0); hashes from external_files.bzl.
# Never commit these binary fixtures into the repository.
FIXTURE_IMAGES: dict[str, dict[str, Any]] = {
    "portrait": {
        "filename": "portrait.jpg",
        "kind": "portrait_close",
        "url": "https://storage.googleapis.com/mediapipe-assets/tasks/testdata/vision/portrait.jpg?generation=1782185108020964",
        "sha256": "a6f11efaa834706db23f275b6115058fa87fc7f14362681e6abe14e82749de3e",
    },
    "pose": {
        "filename": "pose.jpg",
        "kind": "full_body_portrait",
        "url": "https://storage.googleapis.com/mediapipe-assets/tasks/testdata/vision/pose.jpg?generation=1782185208547605",
        "sha256": "c8a830ed683c0276d713dd5aeda28f415f10cd6291972084a40d0d8b934ed62b",
    },
    "burger": {
        "filename": "burger.jpg",
        "kind": "food",
        "url": "https://storage.googleapis.com/mediapipe-assets/tasks/testdata/vision/burger.jpg?generation=1782184424868164",
        "sha256": "97c15bbbf3cf3615063b1031c85d669de55839f59262bbe145d15ca75b36ecbf",
    },
    "cat": {
        "filename": "cat.jpg",
        "kind": "pet",
        "url": "https://storage.googleapis.com/mediapipe-assets/tasks/testdata/vision/cat.jpg?generation=1782184446508641",
        "sha256": "2533197401eebe9410ea4d063f86c43fbd2666f3e8165a38aca155c0d09c21be",
    },
    "living_room": {
        "filename": "living_room.jpg",
        "kind": "interior",
        "url": "https://storage.googleapis.com/mediapipe-assets/tasks/testdata/vision/living_room.jpg?generation=1782184877747422",
        "sha256": "8d74535dfe58e7d62dee99df5ab7741ad373a456797cf4d99048dfd17ccb0d6c",
    },
    "multi_objects": {
        "filename": "multi_objects.jpg",
        "kind": "objects",
        "url": "https://storage.googleapis.com/mediapipe-assets/tasks/testdata/vision/multi_objects.jpg?generation=1782185019846965",
        "sha256": "ada6e36b40519cf0a4fbdf1b535de7fa7d0c472f2c0a08ada8ee5728e16c0c68",
    },
}
