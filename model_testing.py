from __future__ import print_function, division
import torch
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader


class TestDataset(torch.utils.data.Dataset):
    def __init__(self, txt_path, transform=None, loader=None):
        with open(txt_path, 'r') as fh:
            self.image_paths = [line.strip('\n').rstrip().split()[0] for line in fh if line.strip()]

        self.transform = transform
        self.loader = loader if loader is not None else self.default_loader

    @staticmethod
    def default_loader(path):
        return Image.open(path).convert('RGB')

    def __getitem__(self, index):
        img_path = self.image_paths[index]
        img = self.loader(img_path)
        if self.transform is not None:
            img = self.transform(img)
        return img

    def __len__(self):

        return len(self.image_paths)


def load_test_data(test_txt_path, transform, batch_size=16, shuffle=False, num_workers=0):
    """
    load test data
    """
    test_dataset = TestDataset(txt_path=test_txt_path, transform=transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers
    )
    return test_loader


def predict_test(model, test_loader, class_names, device):

    model.eval()
    all_preds = []
    preds_result = []

    with torch.no_grad():
        for inputs in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_preds.append(preds.cpu().numpy())

            batch_pred_names = [class_names[pred_idx] for pred_idx in preds.cpu().numpy()]
            preds_result.extend(batch_pred_names)

    all_preds = np.concatenate(all_preds, axis=0)
    return all_preds, preds_result
