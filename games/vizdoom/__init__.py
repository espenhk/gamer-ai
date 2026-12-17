"""ViZDoom game integration — pixel observations for the CNN policy path.

Wraps the ``vizdoom`` Python API (MIT, Doom-based, headless on Linux, ships
freedoom-based scenarios such as ``basic``).  The observation is a stack of
downsampled grayscale frames plus a few scalar game variables, delivered as
the ``{"flat": ..., "spatial": ...}`` dict consumed by the framework CNN
policies (``cnn`` / ``cnn_discrete``).
"""
