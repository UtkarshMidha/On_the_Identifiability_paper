import json
import time
import argparse
from torch import optim
import torch.utils.data
from physvae import utils
from physvae.advdif.model import VAE
from physvae.advdif.dataloader import MyDataLoader


if __name__ == '__main__':
    with open('{}/args.json'.format('output1'), 'w') as f:
        args = json.load(f)
    print(args)


