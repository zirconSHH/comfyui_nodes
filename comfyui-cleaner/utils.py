import numpy as np
import torch
from PIL import Image, ImageOps


def fitlength(x: int) -> int:
    """将边长补齐为 8 的倍数（LaMa 常用）。"""
    if x % 8 == 0:
        return x
    return int(x // 8 + 1) * 8


def padimage(img: Image.Image) -> Image.Image:
    """将 RGB 图右下发填充到 8 的倍数。"""
    w, h = img.size
    x, y = fitlength(w), fitlength(h)
    if x != w or y != h:
        bg = Image.new("RGB", (x, y), (0, 0, 0))
        bg.paste(img, (0, 0, w, h))
        return bg
    return img


def padmask(img: Image.Image) -> Image.Image:
    """将灰度 mask 右下发填充到 8 的倍数。"""
    w, h = img.size
    x, y = fitlength(w), fitlength(h)
    if x != w or y != h:
        bg = Image.new("L", (x, y), 0)
        bg.paste(img, (0, 0, w, h))
        return bg
    return img


def cropimage(img: Image.Image, w: int, h: int) -> Image.Image:
    """从左上角裁剪为 (w, h)。"""
    return img.crop((0, 0, w, h))


def tensor2pil(image: torch.Tensor) -> Image.Image:
    """
    将 ComfyUI 的 IMAGE 张量转换为 PIL.Image.

    约定:
    - 输入为 float32/float16, 值域 [0, 1]
    - 形状通常为 (H, W, C) 或 (H, W)
    """
    i = 255.0 * image.cpu().numpy()
    img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))
    return img


def pil2comfy(img: Image.Image) -> torch.Tensor:
    """
    将 PIL.Image 转为 ComfyUI 使用的 IMAGE 张量格式: (1, H, W, 3), float32, [0, 1].
    """
    img = ImageOps.exif_transpose(img)
    image = img.convert("RGB")
    array = np.array(image).astype(np.float32) / 255.0
    tensor = torch.from_numpy(array)[None, ...]
    return tensor

