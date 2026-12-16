from typing import Literal

EPCommBackend = Literal["deepep", "uccl", "nccl", "torch_native"]
DISPATCH_EP_BACKENDS: tuple[EPCommBackend, ...] = ("deepep", "uccl", "nccl", "torch_native")
