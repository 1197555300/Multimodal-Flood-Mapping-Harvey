#encoding:utf-8
import logging
import time
import codecs
import sys
import re
from gensim.models import word2vec
from text_model import TextConfig
from gensim.models import FastText
import os
from gensim.models import KeyedVectors

# 训练FastText模型并保存

# 根据标点符号区分句子
re_han = re.compile(u"([\u4E00-\u9FD5a-zA-Z]+)")  # the method of cutting text by punctuation


class Get_Sentences(object):
    # 定义类遍历指定目录下的所有文件，并逐行读取每个文件中的文本内容，将其分割为若干单词，最终以列表的形式返回

    def __init__(self, dirname):
        # 接收参数dirname表示待处理的目录名
        self.dirname = dirname

    def __iter__(self):
        # 迭代函数，用于循环读取一系列文件中的每一行内容
        for fname in os.listdir(self.dirname):
            for line in open(os.path.join(self.dirname, fname), 'r', encoding='windows-1252'):
                yield line.split()      # yield语句使用split方法返回文件中每一行的内容


def train_word2vec(filenames):
    '''
    use word2vec train word vector
    argv:
        filenames: a list of train_filename,test_filename,val_filename
    return:
        save word vector to config.vector_word_filename
    用于使用word2vec算法对指定文件进行训练，生成词向量，并将其保存到指定文件中
    '''
    t1 = time.time()#返回时间戳
    sentences = Get_Sentences(filenames)
    # filenames应该是一个包含三个文件名的列表，分别表示训练集、测试集和验证集的文件名

    logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.INFO)     # 配置日志的格式和输出方式
    # format配置日志消息的输出格式，%后的字符表示属性名称，分别为时间戳、日志级别、日志消息；level设置最低的日志级别，只有大于或等于该级别的日志才会被输出，在这里只有级别为INFO\WARNING\ERROR\CRITICAL的日志信息才会被输出

    model = FastText(sentences, size=600, window=5, min_count=5, workers=8, sg=1)   # 定义模型，sg=1为skip gram模型，sg=0为CBOW模型
    # alpha为学习率；min_count忽略出现次数小于5的单词；size词嵌入大小；window=5表示训练时使用的上下文窗口大小为5；worker用于控制训练的并行数；epoches语料库上的迭代次数

    model.wv.save_word2vec_format(config.vector_word_filename,  # 保存路径
                                  binary=False  # 如果为true则数据将以二进制格式保存你，否则以文本格式保存
                                 )  # 模型的保存，以word2vec形式保存
    print('-------------------------------------------')
    print("Training word2vec model cost %.3f seconds...\n" % (time.time() - t1))#打印运行时间


if __name__ == '__main__':
    config = TextConfig()                      # 读取CNN相关的配置参数，调用的函数为text_model.py中的类
    # filenames = './data/Embedding_vocab data'  # 调用build_vocab产生文件
    filenames = r'C:\Users\Admin\Desktop\洪水识别\1-data\01-Tweets\2-label'  # 调用build_vocab产生文件
    train_word2vec(filenames)

