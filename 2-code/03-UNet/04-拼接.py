import numpy as np
import os
from PIL import Image

# 不重叠切割的拼接
def combine_blocks(imgs_mask_test, size, start):
    num = 0
    predict_labels = np.zeros((1848, 3066))  # 影像大小
    for i in range(imgs_mask_test.shape[0]):
        img = imgs_mask_test[i]  # test也是切成了一块块的，img是第i块，大小是[size,size]

        num_col = 3066 // 64
        num_row = 1848 // 64
        last_row = 1848 - 64 * num_row
        last_col = 3066 - 64 * num_col


        row = num // num_col  # 除以列的块数，返回做除法以后结果的整数部分 num=20时是第一行最后一块
        col = num % num_col  # 返回做除法后的余数

        # 这里开始将切片影像的预测结果进行合并
        if row == 0 and col == 0:  # 第0行第0列的时候（第一块）
            predict_labels[:size, :size] = img
        elif row == 0 and col != 0 and col != num_col - 1:  # 第一行，不是第一列也不是最后一列
            predict_labels[:size, size + (col - 1) * start:size + start * col] = img[:, start:size]  # 只取32列
        elif row == 0 and col == num_col - 1:  # 第一行，最后一列
            predict_labels[:size, size + start * (col - 1):] = img[:size, -last_col:]
        elif row != 0 and row != num_row - 1 and col == 0:  # 第一列，不是第一行也不是最后一行
            predict_labels[(row - 1) * start + size:row * start + size, : size] = img[start:size, :size]
        elif row == num_row - 1 and col == 0:  # 最后一行第一列
            predict_labels[size + start * (row - 1):, :size] = img[-last_row:, :size]
        elif row == num_row - 1 and col != 0 and col != num_col - 1:  # 最后一行，不是第一列也不是最后一列
            predict_labels[size + start * (row - 1):, (col - 1) * start + size:col * start + size] = img[-last_row:, start:size]
        elif row == num_row - 1 and col == num_col - 1:  # 最后一块
            predict_labels[size + start * (row - 1):, size + start * (col - 1):] = img[-last_row:, -last_col:]
        elif row != 0 and row != num_row - 1 and col == num_col - 1:  # 不是第一行也不是最后一行，最后一列
            predict_labels[(row - 1) * start + size:row * start + size, (col - 1) * start + size:] = img[start:size, -last_col:]
        else:  # 中间
            predict_labels[(row - 1) * start + size:row * start + size, size + (col - 1) * start:size + start * col] = img[start:size, start:size]

        num += 1
        print("U-net预测研究区已经融合" + str(num) + "块影像")
    return predict_labels


# 读取检测结果
dir_path = r'D:\paper2\2-code\unet-tf2-main\miou_out\detection-results-2025\predict-result.npy'
img = np.load(dir_path)
predict_img = combine_blocks(img, 128, 64)
predict_img = predict_img.astype(np.uint8)
save_predict_img = Image.fromarray(predict_img)
save_predict_img.save(r'D:\paper2\1-data\Houston\05-commercial satellite data\08-output\predict-result-gt622.png')