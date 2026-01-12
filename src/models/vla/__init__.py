"""Vision-Language-Action (VLA) Models

Multi-modal models that process visual input, language instructions,
and generate actions based on both modalities.

Available models:
    - pi0: Base Vision-Language-Action model.
    - pi05: Enhanced version with improved architecture.
    - pi0fast: Optimized variant for faster inference.
    - rdt2vq: RDT2 model with VQ-VAE action tokenization.
    - rdt2fm: RDT2 model with flow matching.
    - wall_x: Wall-X visual encoder integration.
    - adapter: VLA adapter for transfer learning.
    - rynnecvla: RYNNEC architecture with expert routing.
"""

__all__ = []  # Models auto-register when imported
