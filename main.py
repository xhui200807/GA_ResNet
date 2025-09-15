from __future__ import print_function, division

import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torchvision import datasets, transforms
from PIL import Image

from GA_ResNet import AttentionResNet,BasicBlock
from train_model import train_model
from mode_testing import load_test_data, predict_test


# dataset
class MyDataset(torch.utils.data.Dataset):
    def __init__(self, txt, transform=None, loader=lambda path: Image.open(path).convert('RGB')):
        fh = open(txt, 'r')
        self.imgs = [line.strip('\n').rstrip().split()[0] for line in fh]
        self.transform = transform
        self.loader = loader

    def __getitem__(self, index):
        fn = self.imgs[index]
        img = self.loader(fn)
        if self.transform is not None:
            img = self.transform(img)
        return img

    def __len__(self):
        return len(self.imgs)


def main():
    # 1.
    num_classes = 4  #
    num_epochs = 30  #
    batch_size = 16  #
    val_every_n_batches = 5  #
    data_dir = 'data'  #
    test_txt_path = 'test.txt'  #
    model_save_path = 'save_model'
    model_name ='GA_ResNet'
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 2. data preprocess
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5))], p=0.3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    test_transforms = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 3. load data
    image_datasets = {
        x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
        for x in ['train', 'val']
    }
    dataloaders = {
        x: torch.utils.data.DataLoader(
            image_datasets[x], batch_size=batch_size, shuffle=True, num_workers=0
        ) for x in ['train', 'val']
    }
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    print(f"classname: {class_names}")
    print(f"training data_size: {dataset_sizes['train']}, val data_size: {dataset_sizes['val']}")

    # 4. initialization
    model = AttentionResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)

    if 'ResNet' in model_name:
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
    model = model.to(device)

    # 5.
    criterion = nn.CrossEntropyLoss()
    optimizer_ft = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=5, gamma=0.1)
    #exp_lr_scheduler = lr_scheduler.CosineAnnealingLR(optimizer_ft, T_max=num_epochs, eta_min=1e-6)
    # 6. training
    print("\n===== begin training =====")
    model_ft = train_model(
        model, criterion, optimizer_ft, exp_lr_scheduler,
        dataloaders, dataset_sizes, device,model_save_path,model_name,
        num_epochs=num_epochs, val_every_n_batches=val_every_n_batches
    )


    # 8. load test dataset
    test_loader = load_test_data(
        test_txt_path=test_txt_path,
        transform=test_transforms,
        batch_size=batch_size
    )


    # 9. test
    print("\n===== begin testing =====")
    all_preds, preds_result = predict_test(
        model=model_ft,
        test_loader=test_loader,
        class_names=class_names,
        device=device
    )

    print(f'all_preds:{all_preds}')
    print(f"preds_result:{preds_result}")


if __name__ == "__main__":
    import numpy as np
    main()
