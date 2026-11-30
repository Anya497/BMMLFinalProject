"""Train the base flow matching model on CIFAR-10 (unconditional).

Resumable: full state goes to <out>/last.pt every --resume_every steps and on Ctrl+C,
rerunning the same command continues from it. EMA weights are saved as milestone
checkpoints <out>/ema_XXXXXXX.pt every --save_every steps; these are the candidate
p_ref bases (strongly / moderately undertrained).

Run: uv run python scripts/train_fm.py --out checkpoints/fm_cifar --max_steps 200000
"""

import argparse
import copy
import json
import signal
import time
from pathlib import Path

import torch
from torchvision.utils import save_image

from drlft.data import load_cifar10, to_model_range
from drlft.fm import fm_loss, sample_euler
from drlft.models import make_cifar_unet


def ema_update(ema, net, decay):
    with torch.no_grad():
        for pe, p in zip(ema.parameters(), net.parameters()):
            pe.lerp_(p, 1 - decay)
        for be, b in zip(ema.buffers(), net.buffers()):
            be.copy_(b)


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("checkpoints/fm_cifar"))
    ap.add_argument("--max_steps", type=int, default=200_000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=5000)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--ema_decay", type=float, default=0.9999)
    ap.add_argument("--save_every", type=int, default=5000)
    ap.add_argument("--resume_every", type=int, default=1000)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_compile", action="store_true")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    args.out.mkdir(parents=True, exist_ok=True)

    data = load_cifar10("train", device=dev)  # uint8 on GPU, 150 MB
    net = make_cifar_unet().to(dev)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    step = 0

    last = args.out / "last.pt"
    if last.exists():
        st = torch.load(last, map_location=dev, weights_only=False)
        net.load_state_dict(st["net"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step = st["step"]
        torch.set_rng_state(st["rng_cpu"].cpu())
        torch.cuda.set_rng_state(st["rng_cuda"].cpu())
        print(f"resumed from step {step}")
    else:
        torch.manual_seed(args.seed)
        (args.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    fwd = net if args.no_compile else torch.compile(net)

    def save_resume():
        atomic_save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                         sched=sched.state_dict(), step=step, rng_cpu=torch.get_rng_state(),
                         rng_cuda=torch.cuda.get_rng_state()), last)

    stop = {"flag": False}

    def on_sigint(*_):
        print("\ninterrupt: saving and exiting after this step")
        stop["flag"] = True

    signal.signal(signal.SIGINT, on_sigint)
    signal.signal(signal.SIGTERM, on_sigint)

    logf = open(args.out / "log.jsonl", "a")
    fixed_noise_gen = torch.Generator(device=dev).manual_seed(1234)
    t0, loss_acc = time.time(), 0.0
    net.train()
    while step < args.max_steps and not stop["flag"]:
        idx = torch.randint(0, data.shape[0], (args.bs,), device=dev)
        x1 = to_model_range(data[idx])
        flip = torch.rand(args.bs, device=dev) < 0.5
        x1 = torch.where(flip[:, None, None, None], x1.flip(3), x1)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = fm_loss(fwd, x1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
        opt.step()
        sched.step()
        step += 1
        # EMA with warmup so early milestones are not dominated by the random init
        ema_update(ema, net, min(args.ema_decay, (1 + step) / (10 + step)))
        loss_acc = loss_acc + loss.detach()

        if step % args.log_every == 0:
            dt = time.time() - t0
            rec = dict(step=step, loss=float(loss_acc) / args.log_every, lr=sched.get_last_lr()[0], it_s=args.log_every / dt)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(f"step {step:7d}  loss {rec['loss']:.4f}  {rec['it_s']:.2f} it/s", flush=True)
            t0, loss_acc = time.time(), 0.0
        if step % args.resume_every == 0:
            save_resume()
        if step % args.save_every == 0:
            torch.save(dict(ema=ema.state_dict(), step=step), args.out / f"ema_{step:07d}.pt")
            fixed_noise_gen.manual_seed(1234)
            x = sample_euler(ema, 64, (3, 32, 32), steps=100, generator=fixed_noise_gen)
            save_image((x + 1) / 2, args.out / f"samples_{step:07d}.png", nrow=8)
            t0 = time.time()

    save_resume()
    print(f"saved state at step {step}")


if __name__ == "__main__":
    main()
