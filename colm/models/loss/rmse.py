import torch
# from torch.nn.functional import F
from ...utils import factory


@factory.LOSSES.add_component
class Rmse(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logit, label):
        """
        Forward computation.

        Args:
            logit (Tensor): Logit tensor, the data type is float32, float64. Shape is
                (N, C), where C is number of classes, and if shape is more than 2D, this
                is (N, C, D1, D2,..., Dk), k >= 1.
            label (Tensor): Label tensor, the data type is int64. Shape is (N), where each
                value is 0 <= label[i] <= C-1, and if shape is more than 2D, this is
                (N, D1, D2,..., Dk), k >= 1.
            semantic_weights (Tensor, optional): Weights about loss for each pixels,
                shape is the same as label. Default: None.
        Returns:
            (Tensor): The average loss.
        """
        rmse = (logit - label) ** 2
        rmse = torch.mean(rmse)
        rmse = torch.sqrt(rmse)
        return rmse