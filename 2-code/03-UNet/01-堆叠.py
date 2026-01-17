from osgeo import gdal
import numpy as np

def read_data(file_path):
    dataset = gdal.Open(file_path, gdal.GA_ReadOnly)
    num_bands = dataset.RasterCount
    cols = dataset.RasterXSize
    rows = dataset.RasterYSize

    data = []
    for i in range(1, num_bands + 1):
        band = dataset.GetRasterBand(i)
        band_data = band.ReadAsArray(0, 0, cols, rows)
        data.append(band_data)

    return np.stack(data, axis=-1)

# 读取灾前数据
pre_disaster_data = read_data(r"C:\Users\Admin\Desktop\洪水识别\1-data\02-RS\harvey_aoi_patch_planet_0731_lr_ms.tif")

# 读取灾前ndwi数据
pre_ndwi = read_data(r"C:\Users\Admin\Desktop\MyFlood\0731_NDWI.tif")

# 读取灾前ndvi数据
pre_ndvi = read_data(r"C:\Users\Admin\Desktop\MyFlood\0731_NDVI.tif")

# 读取灾后数据
post_disaster_data = read_data(r"C:\Users\Admin\Desktop\洪水识别\1-data\02-RS\harvey_aoi_patch_planet_0831_lr_ms.tif")

# 读取灾后ndwi数据
post_ndwi = read_data(r"C:\Users\Admin\Desktop\MyFlood\0831_NDWI.tif")

# 读取灾后ndvi数据
post_ndvi = read_data(r"C:\Users\Admin\Desktop\MyFlood\0831_NDVI.tif")

# 将灾前和灾后多波段数据堆叠
stacked_multiband_data = np.concatenate([pre_disaster_data, pre_ndwi], axis=-1)

stacked_multiband_data = np.concatenate([stacked_multiband_data, pre_ndvi], axis=-1)

stacked_multiband_data = np.concatenate([stacked_multiband_data, post_disaster_data], axis=-1)

stacked_multiband_data = np.concatenate([stacked_multiband_data, post_ndwi], axis=-1)

stacked_multiband_data = np.concatenate([stacked_multiband_data, post_ndvi], axis=-1)


# 将堆叠后的数据保存为.npy文件
np.save(r'C:\Users\Admin\Desktop\MyFlood\stacked_data_12.npy', stacked_multiband_data)
print('done')