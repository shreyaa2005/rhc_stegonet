import argparse, json, random
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from rhc.data import CoverDataset
from rhc.model import Encoder, Decoder, Critic
from rhc.image_ops import rgb_to_y, replace_luminance, distort_y
from rhc.metrics import psnr, bit_accuracy, simple_ssim


def main():
    p = argparse.ArgumentParser(description="Train RHC-StegoNet research prototype")
    p.add_argument("--data", default="data/covers")
    p.add_argument("--out", default="outputs/rhc_stegonet.pt")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=2e-4)
    p.add_argument("--mode", choices=["capacity", "robust"], default="robust")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeat", type=int, default=32, help="random crops per image per epoch")
    args = p.parse_args()

    random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = CoverDataset(args.data, args.size, random_crop=True, repeat=args.repeat)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=False)
    encoder = Encoder(args.depth, args.width).to(device)
    decoder = Decoder(args.depth, args.width).to(device)
    critic = Critic().to(device)
    opt_ed = Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=args.lr, betas=(0.5, 0.9))
    opt_c = Adam(critic.parameters(), lr=args.critic_lr, betas=(0.5, 0.9))
    sch_ed = CosineAnnealingLR(opt_ed, T_max=max(1, args.epochs))
    sch_c = CosineAnnealingLR(opt_c, T_max=max(1, args.epochs))
    bce = nn.BCEWithLogitsLoss()
    history = []

    for epoch in range(1, args.epochs+1):
        encoder.train(); decoder.train(); critic.train()
        totals = {"loss": 0.0, "bit_acc": 0.0, "psnr": 0.0, "ssim": 0.0}
        for covers in loader:
            covers = covers.to(device)
            b, _, h, w = covers.shape
            message = torch.randint(0, 2, (b, args.depth, h, w), device=device).float()
            y = rgb_to_y(covers)
            stego_y = encoder(y, message).clamp(0, 1)
            stego = replace_luminance(covers, stego_y)
            # Simulate saving as an 8-bit PNG (straight-through) so the decoder sees real pixel values.
            stego = stego + (torch.round(stego * 255.0) / 255.0 - stego).detach()
            noisy_y = distort_y(rgb_to_y(stego), "identity" if args.mode == "capacity" else "random")
            logits = decoder(noisy_y)

            # Critic update (Wasserstein-style objective with weight clipping).
            opt_c.zero_grad(set_to_none=True)
            c_loss = -(critic(covers).mean() - critic(stego.detach()).mean())
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt_c.step()
            for q in critic.parameters():
                q.data.clamp_(-0.02, 0.02)

            # Encoder/decoder update.
            opt_ed.zero_grad(set_to_none=True)
            msg_loss = bce(logits, message)
            img_loss = nn.functional.mse_loss(stego, covers) + 0.15 * (1 - simple_ssim(stego, covers))
            adv_loss = -critic(stego).mean()
            loss = msg_loss + 8.0 * img_loss + 0.01 * adv_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(decoder.parameters()), 1.0)
            opt_ed.step()

            totals["loss"] += loss.item()
            totals["bit_acc"] += bit_accuracy(logits.detach(), message)
            totals["psnr"] += psnr(covers.detach(), stego.detach())
            totals["ssim"] += simple_ssim(covers.detach(), stego.detach()).item()

        sch_ed.step(); sch_c.step()
        n = max(1, len(loader))
        record = {"epoch": epoch, **{k: v/n for k, v in totals.items()}}
        history.append(record)
        print(json.dumps(record))

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"encoder": encoder.state_dict(), "decoder": decoder.state_dict(), "critic": critic.state_dict(),
                "depth": args.depth, "width": args.width, "size": args.size, "mode": args.mode,
                "history": history}, out)
    out.with_suffix(".json").write_text(json.dumps(history, indent=2))
    print(f"Saved checkpoint: {out}")
    print(f"Device: {device}; training images: {len(ds)}")

if __name__ == "__main__":
    main()
