import VisionTransformer
import argparse
import gc
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torchvision.utils import make_grid #,  save_image

import time
import datetime

import csv

parser = argparse.ArgumentParser(description='')
parser.add_argument('--batch-size', type=int, default=32, help="training batch size")
parser.add_argument('--learning-rate', type=float, default=5.0e-4, help="learning rate for optimizer")
parser.add_argument('--num-epoch', type=int, default=10, help="number of epochs (runs through the whole train set)")
parser.add_argument('--working-dir', type=str, help="directory the final model gets saved to + loss over time")
parser.add_argument('--load', type=str, help="use if you want to load a previous model saved as a .pt file")
parser.add_argument('--debug', action=argparse.BooleanOptionalAction, help="runs one input through the model while printing out the values at each layer")
parser.add_argument('--test', action=argparse.BooleanOptionalAction, help="runs only the test set & calculates accuracy, F1, recall, etc")
parser.add_argument('--reset-history', action=argparse.BooleanOptionalAction, help="overwrite previously existing files in the working dir")
args, _ = parser.parse_known_args()

if (not args.working_dir):
    print("need to specify working dir!!")
    exit(1)

dataset_dir = "~/nns/"

transform_mnist = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]) # (0.1307,), (0.3081,) mean, std of the data, known
mnist_train = datasets.FashionMNIST(root=dataset_dir+'fashionmnist/', train=True, download=True, transform=transform_mnist)
mnist_test = datasets.FashionMNIST(root=dataset_dir+'fashionmnist/', train=False, download=True, transform=transform_mnist)
test_loader = torch.utils.data.DataLoader(mnist_test)

device = torch.device('cuda:0' if torch.cuda.is_available() else "cpu")

model = VisionTransformer.VisionTransformer(device).to(device)

if (args.load):
    model.load_state_dict(torch.load(args.load))
    print("reloaded from file")

optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
loss_func = torch.nn.CrossEntropyLoss()


#mnist_train = torch.utils.data.Subset(mnist_train, list(range(0, 32)))

total_train_loss = []
if (not args.reset_history):
    try:
        total_train_loss = [float(a[1]) for a in [x for x in csv.reader(open(args.working_dir + 'loss.csv'))][0:]]
    except FileNotFoundError:
        pass

def train():
    whole_start_time = time.time()
    train_loader = torch.utils.data.DataLoader(mnist_train, shuffle=True, batch_size=args.batch_size)
    avg_time = 0
    num_batches = 0
    for epoch in range(args.num_epoch):
        train_loss = 0.0
        for i, (dat, label) in enumerate(train_loader):
            start_time = time.time()
            dat, label = dat.to(device), label.to(device)
            res = model(dat)
            loss = loss_func(res.to(device), label)
            loss.backward()
            train_loss += loss.item()
            optimizer.step()
            error = loss.item()

            del res, loss, dat, label
            optimizer.zero_grad()
            gc.collect()
            torch.cuda.empty_cache()
            time_taken = time.time() - start_time
            avg_time = (avg_time * (num_batches) / (num_batches + 1)) + time_taken * (1) / (num_batches + 1)
            num_batches += 1
            print(f"batch {i}/{len(train_loader)} done! time taken: {time_taken}, avg time taken: {avg_time}; eta {datetime.timedelta(seconds = (len(train_loader) - i) \
            * avg_time)}; loss:{error}, mem allocated {torch.cuda.memory_allocated()}                                              ", end="\r")
        print('\n epoch {}: train loss is {}'.format(epoch+1, train_loss))
        total_train_loss.append(train_loss)
        torch.save(model.state_dict(), args.working_dir+'vit.pt')
    whole_end_time = time.time()
    print(f"total time taken: {datetime.timedelta(seconds=(whole_end_time - whole_start_time))}")

def test():
    model.eval()
    pred_results = []
    true_pos = [0] * 10
    true_neg = [0] * 10
    false_pos = [0] * 10
    false_neg = [0] * 10
    correct = 0
    for (dat, true_label) in test_loader:
        pred = model(dat.to(device))
        pred = F.softmax(pred, dim=1)
        pred = pred.argmax(dim=1, keepdim=True)
        if pred.to(device) == true_label.to(device):
            correct += 1
            true_pos[true_label.item()] += 1
            for i in range(0, 10):
                if i == true_label.item():
                    continue
                true_neg[i] += 1
        else:
            false_pos[pred.item()] += 1
            false_neg[true_label.item()] += 1
            for i in range(0, 10):
                if i == true_label.item() or i == pred.item():
                    continue
                true_neg[i] += 1
        pred_results.append(pred[0])
    print('the accuracy is {:.2%}'.format(correct/mnist_test.data.shape[0]))
    print("\t\t" + '\t'.join([str(x) for x in range(10)]))
    precision = [true_pos[x] / (true_pos[x] + false_pos[x]) for x in range(10)]
    recall = [true_pos[x] / (true_pos[x] + false_neg[x]) for x in range(10)]
    f1 = [2 * precision[x] * recall[x] / (precision[x] + recall[x]) for x in range(10)]
    print("precision:\t" + '\t'.join(['{:.2%}'.format(x) for x in precision]))
    print("recall:\t\t" + '\t'.join(['{:.2%}'.format(x) for x in recall]))
    print("f1 score:\t" + '\t'.join(['{:.2%}'.format(x) for x in f1]))

def debug():
    model.toggle_debug()
    train_loader = torch.utils.data.DataLoader(mnist_train, shuffle=True, batch_size=1)
    model([x for x in train_loader][0][0].to(device))
    model.toggle_debug()

if (args.debug):
    debug()
    exit()

if (args.test):
    test()
    exit()

try:
    train()
    test()
    writer = csv.writer(open(args.working_dir + "loss.csv", 'w'))
    for epoch, loss in enumerate(total_train_loss):
        writer.writerow([epoch + 1, loss])
except KeyboardInterrupt:
#    debug()
    writer = csv.writer(open(args.working_dir + "loss.csv", 'w'))
    for epoch, loss in enumerate(total_train_loss):
        writer.writerow([epoch + 1, loss])
