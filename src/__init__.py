"""
Robot Learning Framework

A unified framework for training and deploying Vision-Action (VA),
Vision-Language-Action (VLA), Reward Model (RM), and Reinforcement Learning (RL) models.
"""

from src.models import ensure_model_registered

__all__ = ["ensure_model_registered"]
