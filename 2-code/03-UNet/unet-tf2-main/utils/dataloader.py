import math
import os
from random import shuffle

import numpy as np
import cv2
from PIL import Image
from tensorflow import keras

class UnetDataset(keras.utils.Sequence):
    def __init__(self, annotation_lines, input_shape, batch_size, num_classes, train, dataset_path):
        self.annotation_lines = annotation_lines
        self.length           = len(self.annotation_lines)
        self.input_shape      = input_shape
        self.batch_size       = batch_size
        self.num_classes      = num_classes
        self.train            = train
        self.dataset_path     = dataset_path

    def __len__(self):
        return math.ceil(len(self.annotation_lines) / float(self.batch_size))

    def __getitem__(self, index):
        images, targets = [], []
        for i in range(index * self.batch_size, (index + 1) * self.batch_size):  
            i = i % self.length
            name = self.annotation_lines[i].split()[0]
            
            # 读取 .npy 图像和 label
            img_path = os.path.join(self.dataset_path, "VOC2007/JPEGImages", name + ".npy")
            label_path = os.path.join(self.dataset_path, "VOC2007/SegmentationClass", name + ".png")

            image = np.load(img_path)  # (H, W, 12)
            label = np.array(Image.open(label_path))  # (H, W)

            # 数据增强或 resize
            image, label = self.get_random_data(image, label, self.input_shape, random=self.train)

            label[label >= self.num_classes] = self.num_classes

            images.append(image.astype('float32'))
            targets.append(label.astype('float32'))

        images = np.array(images)
        targets = np.expand_dims(np.array(targets), axis=-1)
        targets = np.concatenate([targets, targets], axis=-1)
        return images, targets

    def on_epoch_end(self):
        shuffle(self.annotation_lines)

    def rand(self, a=0, b=1):
        return np.random.rand() * (b - a) + a

    def get_random_data(self, image, label, input_shape, jitter=.3, random=True):
        h, w = input_shape  # 目标尺寸
        ih, iw, _ = image.shape  # 原图像尺寸

        # 如果不进行数据增强（即固定尺寸）
        if not random:
            scale = min(w / iw, h / ih)  # 根据宽高比缩放图像
            nw, nh = int(iw * scale), int(ih * scale)
            
            # 目标图像的填充
            new_image = np.zeros((h, w, image.shape[2]), dtype=np.float32)
            dx, dy = (w - nw) // 2, (h - nh) // 2
            new_image[dy:dy + nh, dx:dx + nw, :] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)

            # 处理标签
            new_label = np.zeros((h, w), dtype=np.uint8)
            new_label[dy:dy + nh, dx:dx + nw] = cv2.resize(label, (nw, nh), interpolation=cv2.INTER_NEAREST)
            return new_image, new_label

        # 随机缩放和裁剪
        new_ar = iw / ih * self.rand(1 - jitter, 1 + jitter) / self.rand(1 - jitter, 1 + jitter)
        scale = self.rand(0.25, 2)

        # 确保裁剪后的图像尺寸不小于目标尺寸
        if new_ar < 1:
            nh = int(scale * h)
            nw = int(nh * new_ar)
        else:
            nw = int(scale * w)
            nh = int(nw / new_ar)

        # 防止图像被缩小得太小，导致目标图像尺寸无法容纳
        nw = min(nw, w)
        nh = min(nh, h)

        # 重新缩放图像和标签
        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        label = cv2.resize(label, (nw, nh), interpolation=cv2.INTER_NEAREST)

        # 随机翻转图像和标签
        if self.rand() < 0.5:
            image = image[:, ::-1, :]
            label = label[:, ::-1]

        # 填充到目标尺寸
        dx = int(self.rand(0, w - nw))  # 随机选择偏移量
        dy = int(self.rand(0, h - nh))  # 随机选择偏移量

        new_image = np.zeros((h, w, image.shape[2]), dtype=np.float32)
        new_label = np.zeros((h, w), dtype=np.uint8)

        # 填充图像和标签
        new_image[dy:dy + nh, dx:dx + nw, :] = image
        new_label[dy:dy + nh, dx:dx + nw] = label

        return new_image, new_label
