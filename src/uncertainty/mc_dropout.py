"""Monte Carlo Dropout 3D inference and information-theoretic uncertainty decomposition."""

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

@torch.no_grad()
def mc_dropout_predict_3d(
    model: nn.Module,
    volume: torch.Tensor,
    mc_samples: int = 20,
    use_amp: bool = True,
    eps: float = 1e-8,
) -> Dict[str, torch.Tensor]:
    """Perform T stochastic forward passes with Dropout3d enabled to decompose uncertainty.

    Decomposes total predictive uncertainty (Shannon entropy of predictive mean) into:
        - Aleatoric uncertainty: Expected entropy across stochastic passes E[H(y|x,w)]
        - Epistemic uncertainty: Mutual information I(y; w | x) = H(E[p]) - E[H(p)]

    Args:
        model: Trained BayesianResUNet3D exposing `enable_mc_dropout()`.
        volume: Input tensor of shape (B, C, D, H, W).
        mc_samples: Number of stochastic forward passes T.
        use_amp: Whether to use CUDA mixed precision during inference.
        eps: Numerical stability floor for logarithms.

    Returns:
        Dictionary containing `mean_probs`, `pred_labels`, `predictive_entropy`,
        `aleatoric_entropy`, and `epistemic_mi` on CPU.
    """
    if mc_samples < 2:
        raise ValueError("mc_samples must be >= 2 to estimate epistemic variance.")

    if hasattr(model, "enable_mc_dropout"):
        model.enable_mc_dropout()
    else:
        model.eval()

    amp_enabled = use_amp and volume.is_cuda
    prob_sum: torch.Tensor | None = None
    entropy_sum: torch.Tensor | None = None

    for _ in range(mc_samples):
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(volume)
            probs = F.softmax(logits.float(), dim=1)

        sample_entropy = -torch.sum(probs * torch.log(probs.clamp(min=eps)), dim=1)
        if prob_sum is None:
            prob_sum = probs
            entropy_sum = sample_entropy
        else:
            prob_sum = prob_sum + probs
            entropy_sum = entropy_sum + sample_entropy

    assert prob_sum is not None and entropy_sum is not None
    mean_probs = prob_sum / float(mc_samples)
    predictive_entropy = -torch.sum(
        mean_probs * torch.log(mean_probs.clamp(min=eps)), dim=1
    )
    aleatoric_entropy = entropy_sum / float(mc_samples)
    epistemic_mi = torch.clamp(predictive_entropy - aleatoric_entropy, min=0.0)
    pred_labels = torch.argmax(mean_probs, dim=1)

    return {
        "mean_probs": mean_probs.cpu(),
        "pred_labels": pred_labels.cpu(),
        "predictive_entropy": predictive_entropy.cpu(),
        "aleatoric_entropy": aleatoric_entropy.cpu(),
        "epistemic_mi": epistemic_mi.cpu(),
    }
