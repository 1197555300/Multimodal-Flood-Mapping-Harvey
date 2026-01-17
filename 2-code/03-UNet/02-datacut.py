from osgeo import gdal
import numpy as np
import random
from PIL import Image

#制作二维数据集
def base_2Ddata():
    print("制作研究区影像标签")
    label=np.load('baoji-small-label.npy')
    row,col = label.shape
    newlabel = np.zeros([row,col,2],dtype='uint8')#用给定的形状和类型创建一个0矩阵
    
    #将标签进行二维独热编码(异常值255当做0)
    
    for i in range(row):
        for j in range(col):
            if label[i,j] == 1:
                newlabel[i,j,0] = 1
            elif label[i,j] == 2:
                newlabel[i,j,1] = 1

    np.save('baoji-small-newlabel.npy', newlabel)
    print('已完成二维数据集制作及保存！')

#图像切片（直接切割）
def cut_array(total_data, label):
    print('Starting cut array directly...')
    num = 0
    size = 128
    start = 64

    row = total_data.shape[0]
    col = total_data.shape[1]

    length_num = row // start
    width_num = col // start  # 列的块数
    print("切割后共有：{}块".format(length_num * width_num))

    # imgdatas = np.ndarray((length_num*width_num, size, size, 8), dtype='float')  # 块数，大小，最后的数字为波段数
    # imglabels = np.ndarray((length_num*width_num, size, size), dtype=np.uint8)
    for m in range(length_num):
        for n in range(width_num):
            if m != length_num - 1 and n != width_num - 1:  # 不是最后一行也不是最后一列时
                data_sep = total_data[(size-start)*m:(size-start)*m+size , (size-start)*n:(size-start)*n+size, :]
                label_sep = label[(size-start)*m:(size-start)*m+size , (size-start)*n:(size-start)*n+size]
            elif m != length_num - 1 and n == width_num - 1:  # 最后一列时，从最后往前取
                data_sep = total_data[(size-start)*m:(size-start)*m+size , col-size: , :]
                label_sep = label[(size-start)*m:(size-start)*m+size , col-size:]
            elif m == length_num - 1 and n != width_num - 1:  # 最后一行时
                data_sep = total_data[row-size: , (size-start)*n:(size-start)*n+size , :]
                label_sep = label[row-size: , (size-start)*n:(size-start)*n+size]
            else:  # 最后一列和最后一行时
                data_sep = total_data[row-size: , col-size: , :]
                label_sep = label[row-size: , col-size:]
            # np.save(r'C:\Users\Admin\Desktop\MyFlood\DataPhoto\data{}.npy'.format(num), data_sep)
            label_sep = label_sep.astype(np.uint8)
            label_sep = np.squeeze(label_sep)
            gt = Image.fromarray(label_sep)
            gt.save(r'C:\Users\Admin\Desktop\洪水识别\2-code\03-UNet\unet-tf2-main\VOCdevkit\VOC2007\SegmentationClass_gt2\data{}.png'.format(num))
            num += 1
            print("原始数据直接切割已完成" + str(num) + "块")
            # label_sep = label_sep.squeeze(axis=-1)
            # imgdatas[num] = data_sep  # 将数据存为列表
            # imglabels[num] = label_sep
            # num += 1
            # print("原始数据直接切割已完成"+str(num)+"块")

    # row_rand_array = np.arange(imgdatas.shape[0])
    # np.random.shuffle(row_rand_array)
    # imgdatas_test = imgdatas[: , : , : , :]
    # imglabels_test = imglabels[: , : , :]
    # np.save('data_block3_256.npy', imgdatas_test)
    # np.save('label_block3_256.npy', imglabels_test)
    # print('done')

#图像切片（由随机点切割）
def cut_array2(image_num = 1500):
    total_data = np.load('sample3.npy')
    label=np.load('label3.npy')
    size = 64
    print('Starting cut array base random-point...')
    imgdatas2 = np.ndarray((image_num, size, size, 16), dtype='float')
    imglabels2 = np.ndarray((image_num, size, size), dtype=np.uint8)
    i = 0
    X_height,X_width,_ = total_data.shape
    while i < image_num :
        random_width = random.randint(0, X_width - size - 1)
        random_height = random.randint(0, X_height - size - 1)
        if ((label[random_height , random_width] == 0 and 1)
            and (label[random_height , random_width+size-1] == 0 and 1)
            and (label[random_height+size-1 , random_width] == 0 and 1)
            and (label[random_height+size-1 , random_width+size-1] == 0 and 1)):

            data_sep2 = total_data[random_height:random_height+size , random_width:random_width+size , :]
            label_sep2 = label[random_height:random_height+size , random_width:random_width+size]

            # label_ratio = np.count_nonzero(label_sep2 == 1) / (size * size)
            # if label_ratio >= 0.2:
            imgdatas2[i] = data_sep2
            imglabels2[i] = label_sep2
            i=i+1
            print("原始数据基于随机点切割已完成"+str(i)+"块")
        else:
            continue

    np.save('s-train3.npy', imgdatas2)
    np.save('slab-train3.npy', imglabels2)

def cut_array_nooverlay(total_data, label):
    print('Starting cut array directly...')
    num = 0
    size = 128

    row = total_data.shape[0]
    col = total_data.shape[1]

    length_num = row // size + 1
    width_num = col // size + 1  # 列的块数

    imgdatas = np.ndarray((length_num*width_num, size, size, 12), dtype='float')  # 块数，大小，最后的数字为波段数
    imglabels = np.ndarray((length_num*width_num, size, size), dtype=np.uint8)
    for m in range(length_num):
        for n in range(width_num):
            if m != length_num - 1 and n != width_num - 1:  # 不是最后一行也不是最后一列时
                data_sep = total_data[size*m:size*m+size, size*n:size*n+size, :]
                label_sep = label[size*m:size*m+size , size*n:size*n+size]
            elif m != length_num - 1 and n == width_num - 1:  # 最后一列时，从最后往前取
                data_sep = total_data[size*m:size*m+size , col-size: , :]
                label_sep = label[size*m:size*m+size , col-size:]
            elif m == length_num - 1 and n != width_num - 1:  # 最后一行时
                data_sep = total_data[row-size: , size*n:size*n+size , :]
                label_sep = label[row-size: , size*n:size*n+size]
            else:  # 最后一列和最后一行时
                data_sep = total_data[row-size: , col-size: , :]
                label_sep = label[row-size: , col-size:]
            np.save('data{}.npy'.format(num), data_sep)
            label_sep = label_sep.astype(np.uint8)
            label_sep = np.squeeze(label_sep)
            gt = Image.fromarray(label_sep)
            gt.save('data{}.png'.format(num))
            num += 1
            print("原始数据直接切割已完成" + str(num) + "块")
    #         label_sep = label_sep.squeeze(axis=-1)
    #         imgdatas[num] = data_sep  # 将数据存为列表
    #         imglabels[num] = label_sep
    #         num += 1
    #         print("原始数据直接切割已完成"+str(num)+"块")
    #
    # row_rand_array = np.arange(imgdatas.shape[0])
    # np.random.shuffle(row_rand_array)
    # imgdatas_test = imgdatas[: , : , : , :]
    # imglabels_test = imglabels[: , : , :]
    # np.save('data_block1_256_nooverlay.npy', imgdatas_test)
    # np.save('label_block1_256_nooverlay.npy', imglabels_test)
    # print('done')


if __name__ == "__main__":

    total_data = np.load(r"C:\Users\Admin\Desktop\MyFlood\stacked_data_12.npy")
    label_path = r"C:\Users\Admin\Desktop\洪水识别\1-data\03-GroundTruth\gt_clip_1.tif"

    # 'D:\paper2\1-data\Houston\05-commercial satellite data\05-gt_xiugai\gt_clip_1.tif'
    # 'D:\paper2\1-data\Houston\05-commercial satellite data\08-output\FLD.tif'

    # with rasterio.open(label_path) as src:
    #     label = src.read()
    # label = label.transpose(1, 2, 0)
    # label = label[:, :-1]
    data = gdal.Open(label_path)
    label = data.ReadAsArray()
    # label = label.transpose(1,2,0)
    label = label[:-1, :]

    # label[label >= 0] = 1  # 有洪水的是1
    # label[label == -128] = 0
    cut_array(total_data, label)
    # cut_array_nooverlay(total_data, label)


    # cut_array2()
    # base_2Ddata()
    # r'D:\paper2\1-data\2-processed\2-landsat\GT\GT84.tif' 科罗拉多研究区GT
    # label[label == -128] = 0
    # label[(label <= 16) & (label > 0)] = 1  # 有洪水的是1

