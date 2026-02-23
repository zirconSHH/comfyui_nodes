"""
ComfyUI Cleaner node package.

Ports the sd-webui-cleaner LaMa inpainting workflow to ComfyUI.
"""
from .nodes.cleaner import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
