from pathlib import Path

try:
    from litelama import LiteLama
    from litelama.model import download_file
    _LITELAMA_AVAILABLE = True
except ImportError as e:
    LiteLama = None
    download_file = None
    _LITELAMA_AVAILABLE = False
    _LITELAMA_ERROR = str(e)

from comfy.model_management import get_torch_device


EXTENSION_PATH = Path(__file__).parent
MODEL_PATH = EXTENSION_PATH / "models"
LAMA_CHECKPOINT_URL = (
    "https://huggingface.co/anyisalin/big-lama/resolve/main/big-lama.safetensors"
)


def _ensure_model_dir() -> None:
    """
    Ensure the local models directory exists.
    """
    MODEL_PATH.mkdir(parents=True, exist_ok=True)


class LiteLama2(LiteLama if _LITELAMA_AVAILABLE else object):
    """
    Singleton wrapper around LiteLama, adapted from sd-webui-cleaner.

    - 使用与 sd-webui-cleaner 相同的 big-lama.safetensors 权重
    - 默认在 CPU 上加载，推理前再根据 ComfyUI 的设备切换到对应 device
    """

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, checkpoint_path=None, config_path=None):
        # 防止在单例模式下重复初始化
        if getattr(self, "_initialized", False):
            return
        if not _LITELAMA_AVAILABLE:
            raise RuntimeError(
                "litelama 未安装，无法使用 Cleaner LaMa 节点。请运行: pip install litelama==0.1.7"
            )

        self._checkpoint_path = checkpoint_path
        self._config_path = config_path
        self._model = None

        if self._checkpoint_path is None:
            _ensure_model_dir()
            checkpoint_path = MODEL_PATH / "big-lama.safetensors"

            if not checkpoint_path.exists():
                # 与 sd-webui-cleaner 一致的下载地址
                download_file(LAMA_CHECKPOINT_URL, str(checkpoint_path))

            self._checkpoint_path = str(checkpoint_path)

        # 先在 CPU 上加载，后续根据需要迁移到 GPU
        self.load(location="cpu")
        self._initialized = True


def clean_object(image, mask):
    """
    与 sd-webui-cleaner 的 clean_object 类似的入口，但去掉了 WebUI 的 opts 依赖，
    使用 ComfyUI 的设备管理。

    参数:
      - image: PIL.Image
      - mask:  PIL.Image

    返回:
      - [PIL.Image]  单元素列表，方便在上层批处理时统一处理
    """
    lama = LiteLama2()

    init_image = image.convert("RGB")
    mask_image = mask.convert("RGB")

    device = get_torch_device()

    result = None
    try:
        lama.to(device)
        result = lama.predict(init_image, mask_image)
    finally:
        # 推理结束后迁回 CPU，避免长期占用显存
        lama.to("cpu")

    return [result]

