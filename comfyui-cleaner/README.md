# ComfyUI Cleaner (sd-webui-cleaner port)

This is a simple ComfyUI custom node that ports the LaMa-based inpainting workflow from **sd-webui-cleaner** to ComfyUI.

## Install

- 将本仓库克隆到你的 `ComfyUI/custom_nodes/` 目录下  
  `git clone <your-repo-url> comfyui-cleaner`
- 安装依赖（可选，通常 ComfyUI 自带 torch 等）  
  `pip install -r requirements.txt`
- 启动 / 重启 ComfyUI

第一次运行时，如果本地没有 `models/big-lama.safetensors`，会自动从 HuggingFace 下载同款权重。

## Nodes

当前提供 1 个节点：

- **CleanerLaMa**  
  输入：
  - `images`: ComfyUI `IMAGE` 批次
  - `masks`: ComfyUI `MASK` 批次

输出：
- `images`: 清理后的 `IMAGE` 批次

实现上使用和 `sd-webui-cleaner` 相同的 `LiteLama` 推理逻辑，只是改为适配 ComfyUI 的张量输入/输出。

