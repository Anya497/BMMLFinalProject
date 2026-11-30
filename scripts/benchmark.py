"""Timing benchmarks for the compute plan: FM training, sampling, GRPO-like step, DINOv2 and Inception features.

Run: uv run python scripts/benchmark.py [--compile] [--only train,sample,grpo,dino,incep]
"""

import argparse
import time
import warnings

import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
dev = "cuda"


def unet():
    from torchcfm.models.unet.unet import UNetModelWrapper

    return UNetModelWrapper(
        dim=(3, 32, 32), num_res_blocks=2, num_channels=128, channel_mult=[1, 2, 2, 2],
        num_heads=4, num_head_channels=64, attention_resolutions="16", dropout=0.1,
    ).to(dev)


def timeit(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def peak_mem_reset():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def peak_mem():
    return torch.cuda.max_memory_allocated() / 2**30


def bench_train(compile_: bool):
    print("\n== FM training step (CIFAR UNet 35.7M, Adam) ==")
    for bs in (128,):
        for amp in (False, True):
            for comp in ([False, True] if compile_ else [False]):
                peak_mem_reset()
                net = unet()
                fwd = torch.compile(net) if comp else net
                opt = torch.optim.Adam(net.parameters(), lr=2e-4)
                x1 = torch.randn(bs, 3, 32, 32, device=dev)

                def step():
                    x0 = torch.randn_like(x1)
                    t = torch.rand(bs, device=dev)
                    xt = t[:, None, None, None] * x1 + (1 - t[:, None, None, None]) * x0
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                        v = fwd(t, xt)
                    loss = F.mse_loss(v.float(), x1 - x0)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()

                dt = timeit(step, warmup=5 if comp else 3, iters=30)
                print(f"bs={bs} bf16={amp} compile={comp}: {1/dt:6.2f} it/s  ({dt*1e3:.0f} ms/it)  peak {peak_mem():.1f} GB"
                      f"  -> 100k it = {1e5*dt/3600:.1f} h")
                del net, fwd, opt


@torch.no_grad()
def bench_sample():
    print("\n== Sampling forward throughput (no grad) ==")
    net = unet().eval()
    for amp in (False, True):
        for bs in (500, 1000):
            peak_mem_reset()
            x = torch.randn(bs, 3, 32, 32, device=dev)
            t = torch.full((bs,), 0.5, device=dev)

            def f():
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    net(t, x)

            dt = timeit(f, iters=5)
            ips = bs / dt
            print(f"bf16={amp} bs={bs}: {ips:7.0f} img-NFE/s  peak {peak_mem():.1f} GB"
                  f"  -> 10k samples @100 NFE = {1e4*100/ips/60:.1f} min, @20 NFE = {1e4*20/ips/60:.1f} min")


def bench_grpo():
    """Rollout B samples with N SDE steps (no grad), then N fwd+bwd passes on B states (one PPO epoch)."""
    print("\n== GRPO-like iteration (rollout N=10 no-grad + N fwd/bwd, bf16) ==")
    net = unet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-5)
    N = 10
    for B in (32, 64, 128):
        peak_mem_reset()
        ts = torch.linspace(0, 1, N + 1, device=dev)

        def it():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                x = torch.randn(B, 3, 32, 32, device=dev)
                traj = [x]
                for k in range(N):
                    v = net(ts[k].expand(B), x).float()
                    x = x + v * (ts[k + 1] - ts[k]) + 0.1 * torch.randn_like(x)
                    traj.append(x)
            for k in range(N):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    v = net(ts[k].expand(B), traj[k]).float()
                mean = traj[k] + v * (ts[k + 1] - ts[k])
                logp = -((traj[k + 1] - mean) ** 2).sum(dim=(1, 2, 3))
                loss = -(logp * torch.randn(B, device=dev)).mean() * 1e-6
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        dt = timeit(it, warmup=2, iters=5)
        print(f"B={B}: {dt:.2f} s/iter  ({B/dt:.0f} samples/s)  peak {peak_mem():.1f} GB  -> 500 iters = {500*dt/60:.0f} min")


@torch.no_grad()
def bench_dino():
    print("\n== DINOv2-S/14 features @224 ==")
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(dev).eval()
    for bs in (256, 512):
        peak_mem_reset()
        x = torch.rand(bs, 3, 32, 32, device=dev)

        def f():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = F.interpolate(x, size=224, mode="bicubic", align_corners=False)
                m(y)

        dt = timeit(f, iters=5)
        print(f"bs={bs}: {bs/dt:6.0f} img/s  peak {peak_mem():.1f} GB  -> 50k train = {5e4*dt/bs/60:.1f} min")


@torch.no_grad()
def bench_incep():
    print("\n== Inception-v3 (torch-fidelity) features ==")
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

    m = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).to(dev).eval()
    bs = 500
    x = torch.randint(0, 255, (bs, 3, 32, 32), dtype=torch.uint8, device=dev)
    dt = timeit(lambda: m(x), iters=5)
    print(f"bs={bs}: {bs/dt:6.0f} img/s  -> 10k = {1e4*dt/bs:.0f} s, 50k = {5e4*dt/bs/60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--only", default="train,sample,grpo,dino,incep")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    print(torch.cuda.get_device_name(), torch.__version__)
    todo = a.only.split(",")
    if "train" in todo:
        bench_train(a.compile)
    if "sample" in todo:
        bench_sample()
    if "grpo" in todo:
        bench_grpo()
    if "dino" in todo:
        bench_dino()
    if "incep" in todo:
        bench_incep()
