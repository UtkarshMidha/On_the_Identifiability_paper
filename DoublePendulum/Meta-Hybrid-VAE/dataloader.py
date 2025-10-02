# Replace the contents of DoublePendulum/Meta-Hybrid-VAE/dataloader.py

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

class MyDataset(Dataset):
    def __init__(self, file_path, k_shot):
        data = torch.load(file_path)
        self.xt_gt = data['state'] # Corrected
        self.param = data['param']
        self.init = data['init']
        self.labels = data['label'].reshape(-1).int().numpy()
        self.k_shot = k_shot
        self.indices = np.arange(len(self.labels))

        self.spt_idx = {}
        unique_labels = np.unique(self.labels)
        for label in unique_labels:
            self.spt_idx[label] = self.indices[self.labels == label]

    def __len__(self):
        return len(self.xt_gt)

    def __getitem__(self, idx):
        query_label = self.labels[idx]
        context_indices = self.spt_idx[query_label]
        context_indices = context_indices[context_indices != idx]
        
        if len(context_indices) > self.k_shot:
            selected_indices = np.random.choice(context_indices, self.k_shot, replace=False)
        else:
            selected_indices = context_indices

        xt_gt = self.xt_gt[idx]
        xt_D = self.xt_gt[selected_indices]
        x0_gt = self.init[idx]
        param = self.param[idx]
        
        return xt_gt, xt_D, x0_gt, param

def MyDataLoader(file_path, k_shot, batch_size, shuffle):
    return DataLoader(MyDataset(file_path, k_shot), batch_size=batch_size, shuffle=shuffle)