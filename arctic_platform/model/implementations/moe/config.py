from typing import Literal

NativeEPPrecision = Literal["fp32", "mixed", "bf16"]
EPCommBackend = Literal["deepep", "uccl", "nccl", "torch_native"]
DISPATCH_EP_BACKENDS: tuple[EPCommBackend, ...] = ("deepep", "uccl", "nccl", "torch_native")
