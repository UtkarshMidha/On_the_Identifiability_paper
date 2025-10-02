import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader


class MyDataset(Dataset):
    def __init__(self, file_path, k_shot):
        data = torch.load(file_path)
        self.xt_gt = data['state'] # CORRECTED
        self.param = data['param']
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

        # Ensure the query index is not in the context set
        context_indices = context_indices[context_indices != idx]
        
        # Randomly select k_shot indices for the context set
        if len(context_indices) > self.k_shot:
            selected_indices = np.random.choice(context_indices, self.k_shot, replace=False)
        else:
            selected_indices = context_indices # Use all available if less than k_shot

        xt_gt = self.xt_gt[idx]
        xt_D = self.xt_gt[selected_indices]
        param = self.param[idx]
        
        return xt_gt, xt_D, param, ()


def MyDataLoader(file_path, k_shot, batch_size, shuffle):
    return DataLoader(MyDataset(file_path, k_shot), batch_size=batch_size, shuffle=shuffle)