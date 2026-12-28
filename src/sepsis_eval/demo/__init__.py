"""Invented notes and a stand-in model. Nothing here comes from MIMIC."""

from .model import FakeModel
from .notes import make_fake_tasks

__all__ = ["FakeModel", "make_fake_tasks"]
