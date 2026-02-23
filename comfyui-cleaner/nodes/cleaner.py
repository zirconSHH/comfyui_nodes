import torch
from PIL import Image, ImageFilter, ImageOps
from torchvision import transforms

from ..lama import clean_object
from ..utils import tensor2pil, pil2comfy, padimage, padmask, cropimage


class CleanerLaMa:
    """
    CleanerLaMa

    参考 sd-webui-cleaner 的 LaMa 擦除逻辑，适配为 ComfyUI 节点：
    - 输入: IMAGE 批次 + MASK 批次
    - 输出: 处理后的 IMAGE 批次
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "masks": ("MASK",),
                "gaussblur_radius": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 32,
                        "step": 1,
                        "display": "slider",
                    },
                ),
                "invert_mask": ("BOOLEAN", {"default": False}),
            },
        }

    CATEGORY = "Cleaner"
    RETURN_NAMES = ("images",)
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "cleaner_lama"

    def cleaner_lama(self, images, masks, gaussblur_radius, invert_mask):
        """
        images:  (B, H, W, C)  float [0,1]
        masks:   (B, H, W)     float [0,1]   ComfyUI MASK
        """
        to_pil = transforms.ToPILImage()
        results = []

        for image, mask in zip(images, masks):
            # IMAGE -> PIL
            ori_image = tensor2pil(image)
            w, h = ori_image.size

            # MASK -> PIL (灰度)，与 sd-webui-cleaner 一致：白=待修复
            mask_for_pil = mask.unsqueeze(0)
            ori_mask = to_pil(mask_for_pil).convert("L")
            if ori_mask.size != (w, h):
                ori_mask = ori_mask.resize((w, h), Image.Resampling.LANCZOS)

            # 可选反转（仅勾选时反转；默认与 litelama 约定一致：白=待修复）
            if invert_mask:
                ori_mask = ImageOps.invert(ori_mask)

            # 可选高斯模糊，柔化边缘
            if gaussblur_radius > 0:
                ori_mask = ori_mask.filter(ImageFilter.GaussianBlur(radius=gaussblur_radius))

            # 与 comfyui-lama-remover 一致：pad 到 8 的倍数再推理，避免边界异常
            p_image = padimage(ori_image)
            p_mask = padmask(ori_mask)
            if p_mask.size != p_image.size:
                p_mask = p_mask.resize(p_image.size, Image.Resampling.LANCZOS)

            out_list = clean_object(p_image, p_mask)
            if not out_list or out_list[0] is None:
                result_img = ori_image
            else:
                result_img = out_list[0]
                # 裁回原始尺寸
                if result_img.size != (w, h):
                    result_img = cropimage(result_img, w, h)

            results.append(pil2comfy(result_img))

        return (torch.cat(results, dim=0),)


NODE_CLASS_MAPPINGS = {
    "CleanerLaMa": CleanerLaMa,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CleanerLaMa": "Cleaner LaMa (sd-webui)",
}

