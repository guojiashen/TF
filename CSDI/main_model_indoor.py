# -*- coding: utf-8 -*-
"""
main_model_indoor.py

A tiny subclass that reuses the official CSDI_base implementation and adapts its
batch processing to the Indoor mid5 trajectory task.

Put this file in the root of the official ermongroup/CSDI repository.
"""

import torch
from main_model import CSDI_base


class CSDI_IndoorMid5(CSDI_base):
    def __init__(self, config, device, target_dim: int = 2):
        # target_dim=2 corresponds to [x, y]. No map or grid feature is used.
        super(CSDI_IndoorMid5, self).__init__(target_dim, config, device)

    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float()  # [B,T,2]
        observed_mask = batch["observed_mask"].to(self.device).float()  # [B,T,2]
        observed_tp = batch["timepoints"].to(self.device).float()       # [B,T]
        gt_mask = batch["gt_mask"].to(self.device).float()              # [B,T,2]

        # Official CSDI model uses [B,K,L], where K is feature dimension and L is time length.
        observed_data = observed_data.permute(0, 2, 1)  # [B,2,T]
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)

        cut_length = torch.zeros(len(observed_data)).long().to(self.device)
        for_pattern_mask = observed_mask
        return observed_data, observed_mask, observed_tp, gt_mask, for_pattern_mask, cut_length

    def forward(self, batch, is_train: int = 1):
        observed_data, observed_mask, observed_tp, gt_mask, for_pattern_mask, cut_length = self.process_data(batch)

        # Fixed mid5 setting for fair comparison with the FlowField method:
        # condition on points outside [10,14], train/evaluate on the same missing block.
        cond_mask = gt_mask
        side_info = self.get_side_info(observed_tp, cond_mask)
        loss_func = self.calc_loss if is_train == 1 else self.calc_loss_valid
        return loss_func(observed_data, cond_mask, observed_mask, side_info, is_train)

    def evaluate(self, batch, n_samples: int):
        observed_data, observed_mask, observed_tp, gt_mask, _, cut_length = self.process_data(batch)
        with torch.no_grad():
            cond_mask = gt_mask
            target_mask = observed_mask - cond_mask
            side_info = self.get_side_info(observed_tp, cond_mask)
            samples = self.impute(observed_data, cond_mask, side_info, n_samples)
        return samples, observed_data, target_mask, observed_mask, observed_tp
