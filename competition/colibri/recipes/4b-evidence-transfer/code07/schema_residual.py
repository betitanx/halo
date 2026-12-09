"""Optional bilinear term in the Nadia-style Clef joint residual scorer."""
import math
import torch

class StateOptionResidual(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        weight = original[0].weight
        self.width = original[0].out_features
        if weight.shape[1] != 4*self.width:
            raise ValueError("Expected the four Clef feature blocks")
        self.projection = torch.nn.Parameter(weight.new_zeros(self.width,self.width))

    def forward(self, features):
        field, option, _, _ = features.split(self.width, dim=-1)
        projected = torch.nn.functional.linear(field, self.projection)
        extra = (projected * option).sum(dim=-1, keepdim=True) / math.sqrt(self.width)
        return self.original(features) + extra

def configure_head(head, run):
    """Apply the registered decision-head configuration after initializing the shared head."""
    if run not in {"standard","bilinear"}:
        raise ValueError(f"Unknown 4B arm: {run}")
    if run == "bilinear":
        if isinstance(head.residual_scorer,StateOptionResidual):
            raise ValueError("bilinear residual is already installed")
        head.residual_scorer = StateOptionResidual(head.residual_scorer)
    return head
