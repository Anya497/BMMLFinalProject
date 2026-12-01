"""Train the static one-shot DRL discriminator s_psi on DINOv2 features: real train images vs samples of p_ref.

p_ref here is the *policy sampler GRPO will train* (SDE, --sde_steps / --sde_a), not the ODE eval sampler,
because the reward should estimate log p_data / p_ref for the distribution GRPO actually samples from.

Output: checkpoints/disc/<name>.pt with the discriminator state, its config and validation stats.
Run: uv run python scripts/train_discriminator.py --ckpt checkpoints/fm_cifar/ema_0020000.pt --name base20k
"""

import argparse
import json
import warnings
from pathlib import Path

import torch

from drlft.data import to_uint8
from drlft.features import DinoFeatures, extract
from drlft.models import load_cifar_ema
from drlft.rewards import train_discriminator
from drlft.sde import FlowGRPOSigma, sde_rollout

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n_neg", type=int, default=50000)
    ap.add_argument("--sde_steps", type=int, default=10)
    ap.add_argument("--sde_a", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path("checkpoints/disc")
    out.mkdir(parents=True, exist_ok=True)

    neg_path = out / f"{args.name}_neg_dino.pt"
    if neg_path.exists():
        neg = torch.load(neg_path)
    else:
        net = load_cifar_ema(args.ckpt)
        dino = DinoFeatures().cuda()
        g = torch.Generator(device="cuda").manual_seed(args.seed)
        sig = FlowGRPOSigma(a=args.sde_a, t_min=1 / args.sde_steps)
        feats = []
        for i in range(0, args.n_neg, 500):
            x = sde_rollout(net, 500, (3, 32, 32), n_steps=args.sde_steps, sigma_fn=sig, generator=g, amp=True).xs[-1]
            feats.append(extract(dino, to_uint8(x)))
        neg = torch.cat(feats)
        torch.save(neg, neg_path)
        del net, dino
    pos = torch.load("cache/cifar10_train_dino.pt")
    print(f"pos {tuple(pos.shape)}  neg {tuple(neg.shape)}")

    disc, info = train_discriminator(pos, neg, epochs=args.epochs, hidden=args.hidden, depth=args.depth,
                                     dropout=args.dropout, seed=0)
    with torch.no_grad():
        test = torch.load("cache/cifar10_test_dino.pt").cuda()
        s_test = disc(test)
        s_neg = disc(neg[-10000:].cuda())  # mostly train negatives; for scale only
    stats = dict(best=info["best"], logit_test_real_mean=s_test.mean().item(), logit_test_real_std=s_test.std().item(),
                 logit_neg_mean=s_neg.mean().item(), logit_neg_std=s_neg.std().item(),
                 acc_test_real=(s_test > 0).float().mean().item())
    print(json.dumps(stats, indent=1))
    torch.save(dict(state=disc.state_dict(), config=dict(dim=pos.shape[1], hidden=args.hidden, depth=args.depth,
                                                          dropout=args.dropout),
                    args={k: str(v) for k, v in vars(args).items()}, stats=stats, history=info["history"]),
               out / f"{args.name}.pt")


if __name__ == "__main__":
    main()
