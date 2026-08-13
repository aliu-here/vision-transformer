import matplotlib.pyplot as plt
import VisionTransformer
import MaskedAutoencoder
import argparse
import gc
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torchvision.utils import make_grid #,  save_image

transform_mnist = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]) # (0.1307,), (0.3081,) mean, std of the data, known
file = "/home/aliu/nns/torch/mnist_vit/masked-autoencoder/vit.pt"
mnist_train = datasets.FashionMNIST(root='~/nns/fashionmnist/', train=True, download=True, transform=transform_mnist)
mnist_train = torch.utils.data.Subset(mnist_train, list(range(0, 32)))

device = torch.device('cuda:0' if torch.cuda.is_available() else "cpu")
model = MaskedAutoencoder.MAETrain(device).to(device)
model.eval()
model.load_state_dict(torch.load(file))

test_loader = torch.utils.data.DataLoader(mnist_train)
num_images = 10
index = 0
for dat, label in test_loader:
    if (index == num_images):
        break
    plt.subplot(2,num_images,index * 2 + 1)
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.imshow(dat.squeeze(), cmap='gray', interpolation='none')
    plt.subplot(2,num_images,index * 2 + 2)
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    out = model(dat.to(device)).cpu().detach().squeeze()
    plt.imshow(out, cmap='gray', interpolation='none')
    index += 1
plt.show()
