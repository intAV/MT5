import torch
import config


def get_device():
    requested = getattr(config, "DEVICE", "cuda:0")
    require_cuda = getattr(config, "REQUIRE_CUDA", True)
    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            message = ("配置要求使用 CUDA，但 torch.cuda.is_available() 为 False。"
                       "请检查 NVIDIA 驱动、PyTorch CUDA wheel 和当前 Python 环境。")
            if require_cuda:
                raise RuntimeError(message)
            print("WARNING:", message, "回退到 CPU。")
            return torch.device("cpu")
        device = torch.device(requested)
        index = device.index or 0
        if index >= torch.cuda.device_count():
            raise RuntimeError(f"请求的 GPU {index} 不存在，当前检测到 {torch.cuda.device_count()} 张 GPU。")
        torch.cuda.set_device(index)
        if getattr(config, "CUDNN_BENCHMARK", False):
            torch.backends.cudnn.benchmark = True
        props = torch.cuda.get_device_properties(index)
        print(f"Device: {device} | GPU: {props.name}")
        print(f"GPU memory: {props.total_memory / 1024**3:.2f} GiB")
        print(f"PyTorch CUDA runtime: {torch.version.cuda}")
        print(f"GPU capability: {props.major}.{props.minor}")
        return device
    if require_cuda:
        raise RuntimeError("REQUIRE_CUDA=True，但 DEVICE 未设置为 CUDA。")
    print(f"Device: {requested}")
    return torch.device(requested)
