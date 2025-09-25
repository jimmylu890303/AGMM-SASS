import numpy as np
import matplotlib.pyplot as plt
from dataset.transform import *
import math
import os
from PIL import Image
import random
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm
from util.utils import *
import torch
from torch.utils.data import DataLoader
from model.tools import *
from skimage import color

class VocDataset(Dataset):
    def __init__(self, name, root, mode, size, aug=True):
        """
        :param name: dataset name, pascal or cityscapes
        :param root: root path of the dataset.
        :param mode: train: supervised learning only with labeled images, no unlabeled images are leveraged.
                     label: pseudo labeling the remaining unlabeled images.
                     semi_train: semi-supervised learning with both labeled and unlabeled images.
                     val: validation.

        :param size: crop size of training images.
        """
        self.name = name
        self.root = root
        self.mode = mode
        self.size = size
        self.aug = aug
        self.ignore_class = 21  # voc

        self.img_path = root + '/JPEGImages/'
        self.true_mask_path = root + '/SegmentationClass/'

        if mode == 'val':
            self.label_path = self.true_mask_path
            id_path = 'dataset/splits/%s/val.txt' % name
            with open(id_path, 'r') as f:
                self.ids = f.read().splitlines()

        else:
            id_path = 'dataset/splits/%s/train.txt' % name
            with open(id_path, 'r') as f:
                self.ids = f.read().splitlines()

            if mode == 'full':
                self.label_path = self.true_mask_path
            elif mode == 'point':
                self.label_path = root + '/point/segcls'
            elif mode == 'scribble':
                self.label_path = root + '/scribble/seginst'

            else:
                self.label_path = root + '/scribble/seginst'

    def get_cls_label(self, cls_label):
        cls_label_set = list(cls_label)

        if self.ignore_class in cls_label_set:
            cls_label_set.remove(self.ignore_class)
        if 255 in cls_label_set:
            cls_label_set.remove(255)

        cls_label = np.zeros(self.ignore_class)
        for i in cls_label_set:
            cls_label[i] += 1
        cls_label = torch.from_numpy(cls_label).float()
        return cls_label

    def __getitem__(self, item):
        id = self.ids[item]
        img = Image.open(os.path.join(self.img_path, id.split(' ')[0]))
        mask = Image.open(os.path.join(self.label_path, id.split(' ')[1]))

        if self.mode == 'val':
            img, mask = normalize(img, mask)
            return img, mask, id

        cls_label = np.unique(np.asarray(mask))

        # basic augmentation on all training images
        img, mask = resize([img, mask], (0.5, 2.0))
        img, mask = crop([img, mask], self.size)
        img, mask = hflip(img, mask, p=0.5)

        # # strong augmentation
        if self.aug:
            if random.random() < 0.5:
                img = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img)
            img = transforms.RandomGrayscale(p=0.1)(img)
            img = blur(img, p=0.5)
            img = random_bright(img, p=0.5)

        img, mask = normalize(img, mask)
        cls_label = self.get_cls_label(cls_label)
        return img, mask, cls_label, id

    def __len__(self):
        return len(self.ids)


class CityDataset(Dataset):
    def __init__(self, name, root, mode, size, aug=True):
        """
        :param name: dataset name, pascal or cityscapes
        :param root: root path of the dataset.
        :param mode: train: supervised learning only with labeled images, no unlabeled images are leveraged.
                     label: pseudo labeling the remaining unlabeled images.
                     semi_train: semi-supervised learning with both labeled and unlabeled images.
                     val: validation.

        :param size: crop size of training images.
        """
        self.name = name
        self.root = root
        self.mode = mode
        self.size = size
        self.aug = aug
        self.ignore_class = 19  # city

        self.img_path = root
        self.true_mask_path = root

        if mode == 'val':
            self.label_path = self.true_mask_path
            id_path = 'dataset/splits/%s/val.txt' % name
            with open(id_path, 'r') as f:
                self.ids = f.read().splitlines()

        else:
            id_path = 'dataset/splits/%s/train.txt' % name
            with open(id_path, 'r') as f:
                self.ids = f.read().splitlines()

            if mode == 'label':
                self.label_path = self.true_mask_path

            elif mode == 'point':
                self.label_path = root + '/100clicks'

            else:
                self.label_path = root + '/random_50clicks'

    def get_cls_label(self, cls_label):
        cls_label_set = list(cls_label)

        if self.ignore_class in cls_label_set:
            cls_label_set.remove(self.ignore_class)
        if 255 in cls_label_set:
            cls_label_set.remove(255)

        cls_label = np.zeros(self.ignore_class)
        for i in cls_label_set:
            cls_label[i] += 1
        cls_label = torch.from_numpy(cls_label).float()
        return cls_label

    def __getitem__(self, item):
        id = self.ids[item]
        img = Image.open(os.path.join(self.img_path, id.split(' ')[0]))

        if self.mode == 'val':
            mask = Image.open(os.path.join(self.label_path, id.split(' ')[1]))
            img, mask = normalize(img, mask)
            return img, mask, id

        if self.mode == 'view':
            mask = Image.open(os.path.join(self.label_path, id.split(' ')[1].split('/')[-1]))
            true_mask = Image.open(os.path.join(self.true_mask_path, id.split(' ')[1]))
            img, mask, true_mask = resize([img, mask, true_mask], (0.5, 2.0))
            img, mask, true_mask = crop([img, mask, true_mask], self.size)

            img, mask = normalize(img, mask)
            true_mask = torch.from_numpy(np.asarray(true_mask)).long()
            return img, mask, true_mask, id

        # weak train
        mask = Image.open(os.path.join(self.label_path, id.split(' ')[1].split('/')[-1]))
        cls_label = np.unique(np.asarray(mask))
        # basic augmentation on all training images
        img, mask = resize([img, mask], (0.5, 2.0))
        img, mask = crop([img, mask], self.size)
        img, mask = hflip(img, mask, p=0.5)

        if self.aug:
            # # strong augmentation
            if random.random() < 0.5:
                img = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img)
            img = transforms.RandomGrayscale(p=0.1)(img)
            img = blur(img, p=0.5)
            img = random_bright(img, p=0.5)

        img, mask = normalize(img, mask)
        cls_label = self.get_cls_label(cls_label)
        return img, mask, cls_label, id

    def __len__(self):
        return len(self.ids)


class HEDJitter(object):
    """Randomly perturbe the HED color space value an RGB image.
    First, it disentangled the hematoxylin and eosin color channels by color deconvolution method using a fixed matrix.
    Second, it perturbed the hematoxylin, eosin and DAB stains independently.
    Third, it transformed the resulting stains into regular RGB color space.
    Args:
        theta (float): How much to jitter HED color space,
         alpha is chosen from a uniform distribution [1-theta, 1+theta]
         betti is chosen from a uniform distribution [-theta, theta]
         the jitter formula is **s' = \alpha * s + \betti**
    """
    def __init__(self, theta=0.): # HED_light: theta=0.05; HED_strong: theta=0.2
        # assert isinstance(theta, numbers.Number), "theta should be a single number."
        self.theta = theta
        self.alpha = np.random.uniform(1-theta, 1+theta, (1, 3))
        self.betti = np.random.uniform(-theta, theta, (1, 3))

    @staticmethod
    def adjust_HED(img, alpha, betti):
        img = np.array(img)

        s = np.reshape(color.rgb2hed(img), (-1, 3))
        ns = alpha * s + betti  # perturbations on HED color space
        nimg = color.hed2rgb(np.reshape(ns, img.shape))

        imin = nimg.min()
        imax = nimg.max()
        rsimg = (255 * (nimg - imin) / (imax - imin)).astype('uint8')  # rescale to [0,255]
        # transfer to PIL image
        return Image.fromarray(rsimg)

    def __call__(self, img):
        return self.adjust_HED(img, self.alpha, self.betti)

    def __repr__(self):
        format_string = self.__class__.__name__ + '('
        format_string += 'theta={0}'.format(self.theta)
        format_string += ',alpha={0}'.format(self.alpha)
        format_string += ',betti={0}'.format(self.betti)
        return format_string


class TrainDataset(Dataset):
    """
    低倍率輔助高倍率訓練
    """
    def __init__(self, root):
        self.root = root
        self.high_res_dir = os.path.join(root, 'train', "level1")
        self.high_res_mask_dir = os.path.join(root, 'train', "mask")
        self.low_res_dir = os.path.join(root, 'train', "level3")

        self.high_res_imgs = sorted(os.listdir(self.high_res_dir))
        self.low_res_imgs = sorted(os.listdir(self.low_res_dir))

        self.to_tensor  = transforms.ToTensor()
        self.hed_jitter = HEDJitter(theta=0.05)

    def __getitem__(self, index):
        img_id = self.high_res_imgs[index]
        # 高倍率照片
        high_res_img = Image.open(os.path.join(self.high_res_dir, img_id)).convert("RGB")
        high_res_mask = Image.open(os.path.join(self.high_res_mask_dir, img_id)) 
        # 低倍率照片
        low_res_img = Image.open(os.path.join(self.low_res_dir, img_id.replace("_high", "_low"))).convert("RGB")
        if random.random() < 0.5:
            high_res_img = high_res_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            low_res_img = low_res_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            high_res_mask = high_res_mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            
            low_res_img = self.hed_jitter(low_res_img)
            high_res_img = self.hed_jitter(high_res_img)

        low_res_img = self.to_tensor(low_res_img)
        high_res_img = self.to_tensor(high_res_img)
        high_res_mask = torch.from_numpy(np.asarray(high_res_mask).copy()).long()

        return {
            "low_res_img": low_res_img,
            "high_res_img": high_res_img,
            "high_res_mask": high_res_mask,
            "img_id": img_id
        }
    def __len__(self):
        return len(self.high_res_imgs)

class ValidDataset(Dataset):
    """
    低倍率輔助高倍率訓練
    """
    def __init__(self, root):
        self.root = root
        self.high_res_dir = os.path.join(root, 'val', "level1")
        self.high_res_mask_dir = os.path.join(root, 'val', "mask")
        self.low_res_dir = os.path.join(root, 'val', "level3")

        self.high_res_imgs = sorted(os.listdir(self.high_res_dir))
        self.low_res_imgs = sorted(os.listdir(self.low_res_dir))

        self.to_tensor  = transforms.ToTensor()

    def __getitem__(self, index):
        img_id = self.high_res_imgs[index]
        # 高倍率照片
        high_res_img = Image.open(os.path.join(self.high_res_dir, img_id)).convert("RGB")
        high_res_mask = Image.open(os.path.join(self.high_res_mask_dir, img_id)) 
        # 低倍率照片
        low_res_img = Image.open(os.path.join(self.low_res_dir, img_id.replace("_high", "_low"))).convert("RGB")
       
        low_res_img = self.to_tensor(low_res_img)
        high_res_img = self.to_tensor(high_res_img)
        high_res_mask = torch.from_numpy(np.asarray(high_res_mask).copy()).long()

        return {
            "low_res_img": low_res_img,
            "high_res_img": high_res_img,
            "high_res_mask": high_res_mask,
            "img_id": img_id
        }
    def __len__(self):
        return len(self.high_res_imgs)