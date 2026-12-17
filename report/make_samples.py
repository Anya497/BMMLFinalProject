"""Sample grids (same noise) for base 200k, base 250k, Energy s20, MMD s20 via dopri5.

Run: python report/make_samples.py report/figures/samples
"""
import sys, torch
from PIL import Image
from drlft.models import load_cifar_ema
from drlft.fm import sample_dopri5
out = sys.argv[1]
cks = {
    "base200k": "checkpoints/fm_cifar/ema_0200000.pt",
    "base250k": "checkpoints/fm_cifar/ema_0250000.pt",
    "energy_s20": "runs/cifar_grpo_200k_fix/energy_s20_lr2e-6/beta0/last.pt",
    "mmd_s20": "runs/cifar_grpo_200k_fix/mmd_s20_lr2e-6/beta0/last.pt",
}
for name, ck in cks.items():
    net = load_cifar_ema(ck)
    g = torch.Generator(device="cuda").manual_seed(123)
    x, _ = sample_dopri5(net, 40, (3, 32, 32), generator=g)
    x = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().cpu()  # (40,3,32,32)
    rows, cols, pad = 5, 8, 2
    W, H = cols * (32 + pad) + pad, rows * (32 + pad) + pad
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    for i in range(rows * cols):
        im = Image.fromarray(x[i].permute(1, 2, 0).numpy())
        canvas.paste(im, (pad + (i % cols) * (32 + pad), pad + (i // cols) * (32 + pad)))
    canvas.resize((W * 4, H * 4), Image.NEAREST).save(f"{out}/samples_{name}.png")
    print(name, "ok", flush=True)
    del net; torch.cuda.empty_cache()
