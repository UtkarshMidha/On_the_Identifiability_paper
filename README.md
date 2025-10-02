Replication of "On the Identifiability of Hybrid Deep Generative Models"
This repository contains my attempt to replicate the experiments from the paper "On the Identifiability of Hybrid Deep Generative Models." The goal was to reproduce the results using the supplementary code provided by the authors.

Current Status: Experiments Blocked
As of now, I have been unable to successfully run any of the four experiments to completion. This is due to a combination of missing data generation scripts, numerous bugs in the provided source code, and an unavailable dataset for one of the experiments.

This README documents the extensive debugging process I undertook for each experiment. The code in this repository includes all of my attempted fixes.

Comprehensive Report on Replication Issues
Below is a summary of the flaws and errors I encountered for each experiment and the actions I took to try and resolve them.

1. Advection-Diffusion System
This was the first experiment I attempted. I found the original code to be non-functional and that it required a complete replacement of a core architectural component to even run.

Flaw 1: Missing Data Generation Script

The script to generate the dataset was not provided.

My Action: I located the external generate.py script from the source paper ("Physics-integrated variational autoencoders...") and used it to create the raw .npy data files.

Flaw 2: Incorrect Data Format

The experiment code expected PyTorch (.pt) files, but the generation script produced NumPy (.npy) files.

My Action: I created and ran a convert_data.py script to transform the data into the required format.

Error 1: KeyError: 'x'

Cause: The dataloader.py expected the data key 'x', but my conversion script saved it as 'state'.

My Action: I modified dataloader.py to correctly read data['state'].

Error 2: AssertionError: Torch not compiled with CUDA enabled

Cause: The train.py and test_model.py scripts were hardcoded to use a GPU.

My Action: I modified both scripts to use device = 'cpu'.

Error 3 (Final Blocker): RuntimeError: mat1 and mat2 shapes cannot be multiplied

Cause: The unet.py architecture was fundamentally incompatible with the non-square 20x50 dimensions of the data, causing errors related to input channels, output channels, and internal skip-connections.

My Action: After several attempted fixes, I ultimately had to replace the buggy U-Net with a functional, dimension-agnostic SimpleConvNet to make the experiment runnable.

2. Forced Damped Pendulum
This experiment suffered from similar setup and configuration bugs.

Flaw 1: Missing Data Generation Script

The script to generate the dataset was not provided.

My Action: I located the external generate.py script and used it to create the raw .txt data files.

Flaw 2: Incorrect Data Format & Location

The code required .pt files and also expected configuration files (args_*.json) to be in a different directory.

My Action: I created and ran a convert_data.py script and manually moved the .json files to the correct data/ subfolder.

Error 1 - 3 (Setup Errors):

I encountered and fixed the same KeyError, AssertionError (CUDA), and FileNotFoundError (for the output directory) as in the first experiment.

My Actions: I modified the dataloader.py and train.py scripts accordingly.

Error 4 (Final Blocker): RuntimeError: Sizes of tensors must match...

Cause: A persistent batch size mismatch between config.py and train.py, indicating inconsistent configuration handling.

My Action: I attempted multiple fixes, including setting the batch size in config.py and removing hardcoded values in train.py, but the issue persisted.

3. Simulated Double Pendulum
This experiment contained the most extensive set of bugs.

Flaw 1: Missing Data Generation Script

The script was not provided.

My Action: I wrote a new generate.py script from scratch based on the paper's Appendix A.3. I also created run_generation.sh and convert_data.py to manage the data pipeline.

Error 1: FileNotFoundError (Pre-trained Model)

Cause: The training scripts tried to load a pre-trained model that didn't exist.

My Action: I commented out the model.load_state_dict(...) line in all trainX.py scripts.

Error 2: Multiple RuntimeErrors (Tensor Dimensions)

Cause: The model.py code contained numerous dimension mismatch errors related to incorrect reshaping, concatenation of 3D/2D tensors, and incompatible MLP definitions.

My Action: I applied several detailed fixes to the Encoders class and the encode method in model.py.

Error 3: ZeroDivisionError

Cause: The priors method in model.py did not handle the edge case of an empty context set.

My Action: I added a safeguard (if K > 0:) to the priors method to prevent division by zero.

Error 4 (Final Blocker): AssertionError: underflow in dt 0.0

Cause: The ODE solver (torchdiffeq) became numerically unstable when simulating the chaotic double pendulum system.

My Action: I systematically tried to fix this by (1) switching the solver from 'euler' to 'dopri5', (2) relaxing the solver's tolerances to 1e-5, and (3) further relaxing the tolerances to 1e-4. The error persisted, indicating a fundamental instability in the provided model-solver combination.

4. Real Double Pendulum
Flaw: Unavailable Dataset

Cause: The experiment requires a specific, physical dataset from the "Robust Hybrid Learning..." paper.

My Action: I investigated the source and confirmed that the download link for this dataset is broken and no longer active.

Status: This experiment cannot be performed.
