# hamer_model.py — Import proxy module for Project 5
# This file re-exports the main model implementations from hamer.py
# Allows imports in train.py and realtime_hand.py to remain simple and consistent across projects

# Import model building factory function from hamer module
from hamer import build_model
# Import Vision Transformer backbone class
from hamer import ViTBackbone
# Import baseline MANO regressor (Project 3 style, single query token)
from hamer import BaselineMANORegressor
# Import METRO-style hand regressor with multiple template tokens and decoder layers
from hamer import METROHandRegressor

# Define public API for this module - items that can be imported by other scripts
__all__ = ["build_model", "ViTBackbone", "BaselineMANORegressor", "METROHandRegressor"]
