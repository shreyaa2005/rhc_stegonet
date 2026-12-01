import math
import torch
import torch.nn.functional as F


def psnr(a, b):
    mse = F.mse_loss(a, b).item()
    return float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)


def bit_accuracy(logits, message):
    return ((torch.sigmoid(logits) >= 0.5) == (message >= 0.5)).float().mean().item()


def simple_ssim(a, b):
    # Compact differentiable SSIM approximation for training/evaluation.
    mu_a = F.avg_pool2d(a, 7, 1, 3)
    mu_b = F.avg_pool2d(b, 7, 1, 3)
    sigma_a = F.avg_pool2d(a*a, 7, 1, 3) - mu_a*mu_a
    sigma_b = F.avg_pool2d(b*b, 7, 1, 3) - mu_b*mu_b
    sigma_ab = F.avg_pool2d(a*b, 7, 1, 3) - mu_a*mu_b
    c1, c2 = 0.01**2, 0.03**2
    value = ((2*mu_a*mu_b+c1)*(2*sigma_ab+c2))/((mu_a*mu_a+mu_b*mu_b+c1)*(sigma_a+sigma_b+c2)+1e-8)
    return value.mean()
