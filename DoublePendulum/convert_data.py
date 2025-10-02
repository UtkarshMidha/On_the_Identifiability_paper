import torch
import numpy as np
import os

def convert_and_save(split_name, output_dir):
    print(f"Processing '{split_name}' data...")
    data_path = f"data_{split_name}.npy"
    params_path = f"true_params_{split_name}.txt"
    output_path = os.path.join(output_dir, f"data_{split_name}.pt")

    state_data = np.load(data_path)
    params_data = np.loadtxt(params_path, skiprows=1)

    state_tensor = torch.from_numpy(state_data).float()
    params_tensor = torch.from_numpy(params_data).float()

    num_samples = state_tensor.shape[0]
    label_tensor = torch.arange(num_samples)

    # For this experiment, the model also needs initial conditions
    # We can extract them from the first timestep of the state
    init_tensor = state_tensor[:, 0, :]

    structured_data = {
        'state': state_tensor,
        'param': params_tensor,
        'label': label_tensor,
        'init': init_tensor
    }

    os.makedirs(output_dir, exist_ok=True)
    torch.save(structured_data, output_path)
    print(f"Successfully saved converted data to '{output_path}'")
    print("-" * 20)

if __name__ == "__main__":
    output_directory = "./Meta-Hybrid-VAE/data/"
    convert_and_save("train", output_directory)
    convert_and_save("valid", output_directory)
    convert_and_save("test", output_directory)

    # Also move the args_*.json files
    for split in ['train', 'valid', 'test']:
        os.rename(f'args_{split}.json', os.path.join(output_directory, f'args_{split}.json'))
    print("Moved args_*.json files.")