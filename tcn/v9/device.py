import torch
import config


def get_device(force_cpu=False):
    if force_cpu:
        return torch.device("cpu")
    requested = getattr(config, "DEVICE", "cuda:0")
    if requested.startswith("cuda") and torch.cuda.is_available():
        dev = torch.device(requested)
        idx = dev.index or 0
        torch.cuda.set_device(idx)
        torch.backends.cudnn.benchmark = bool(getattr(config, "CUDNN_BENCHMARK", True))
        p = torch.cuda.get_device_properties(idx)
        print(f"训练设备: {dev} | GPU: {p.name} | 显存 {p.total_memory / 1024**3:.1f} GiB | CUDA {torch.version.cuda}")
        return dev
    if requested.startswith("cuda") and getattr(config, "REQUIRE_CUDA", False):
        raise RuntimeError("REQUIRE_CUDA=True 但 CUDA 不可用。")
    print("训练设备: CPU")
    return torch.device("cpu")
