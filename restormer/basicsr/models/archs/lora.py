"""
Architecture-agnostic LoRA for restoration backbones.

Every pointwise (1x1, groups=1) convolution -- the linear maps of Restormer's attention
(qkv, project_out) and FFN (project_in/out), and of NAFNet/PromptIR blocks -- gets a
low-rank residual  W x + (alpha/r) B A x  with B zero-initialised, so injection leaves the
network's output unchanged. The same hook later carries physically indexed adapters
(a hypernetwork producing A/B from the configuration parameters).
"""
import torch.nn as nn


class LoRAConv1x1(nn.Module):
    def __init__(self, base: nn.Conv2d, rank=8, alpha=8.0):
        super().__init__()
        self.base = base
        self.down = nn.Conv2d(base.in_channels, rank, 1, bias=False)
        self.up = nn.Conv2d(rank, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))


def inject_lora(net: nn.Module, rank=8, alpha=8.0):
    """Wrap every 1x1, groups=1 Conv2d in `net` in place. Returns the wrapped module names."""
    targets = [(name, mod) for name, mod in net.named_modules()
               if isinstance(mod, nn.Conv2d) and mod.kernel_size == (1, 1) and mod.groups == 1]
    for name, mod in targets:
        parent = net.get_submodule(name.rsplit('.', 1)[0]) if '.' in name else net
        setattr(parent, name.rsplit('.', 1)[-1], LoRAConv1x1(mod, rank, alpha))
    return [n for n, _ in targets]


def lora_parameters(net: nn.Module):
    return [p for m in net.modules() if isinstance(m, LoRAConv1x1) for p in (m.down.weight, m.up.weight)]


def norm_parameters(net: nn.Module):
    """Affine parameters of every normalisation layer (Restormer's LayerNorm bodies, NAFNet's LayerNorm2d)."""
    return [p for m in net.modules() if 'Norm' in type(m).__name__ for p in m.parameters(recurse=False)]
