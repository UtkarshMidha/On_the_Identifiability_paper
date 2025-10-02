import torch
import numpy as np
import os

def convert_and_save(split_name, output_dir):
    """
    Loads .npy data and .txt params, converts them to PyTorch tensors,
    structures them into a dictionary, and saves as a .pt file.
    """
    print(f"Processing '{split_name}' data...")

    # Define file paths
    data_path = f"data_{split_name}.npy"
    params_path = f"true_params_{split_name}.txt"
    output_path = os.path.join(output_dir, f"data_{split_name}.pt")

    # Load the raw data and parameters
    state_data = np.load(data_path)
    params_data = np.loadtxt(params_path, skiprows=1) # Skip header

    # The model expects data in (samples, timesteps, features) format.
    # The generation script saves it as (samples, features, timesteps).
    # We need to transpose the last two dimensions.
    state_data = np.transpose(state_data, (0, 2, 1))

    # Convert to PyTorch tensors
    state_tensor = torch.from_numpy(state_data).float()
    params_tensor = torch.from_numpy(params_data).float()

    # The dataloader needs a 'label' for grouping context/query sets.
    # For this dataset, each sample is its own "task" or "label".
    num_samples = state_tensor.shape[0]
    label_tensor = torch.arange(num_samples)

    # Create the final dictionary
    structured_data = {
        'state': state_tensor,    # Shape: [num_samples, len_episode, n_grids]
        'param': params_tensor,   # Shape: [num_samples, num_params]
        'label': label_tensor     # Shape: [num_samples]
    }

    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Save the structured data as a .pt file
    torch.save(structured_data, output_path)
    print(f"Successfully saved converted data to '{output_path}'")
    print("-" * 20)


if __name__ == "__main__":
    # Define the output directory for the Meta-Hybrid-VAE code
    output_directory = "./Meta-Hybrid-VAE/data/"

    # Convert all three splits
    convert_and_save("train", output_directory)
    convert_and_save("valid", output_directory)
    convert_and_save("test", output_directory)