from collections import Counter
import tensorflow.contrib.keras as kr
# import keras as kr    #tf2
import numpy as np
import codecs
import re
import csv
import tensorflow as tf


def read_file(filename):   # read csv file
    """
    Args:
        filename: trian_filename, test_filename, val_filename
    Returns:
        two list where the first is lables and the second is contents cut by jieba

    """
    # re_han = re.compile(u"([\u4E00-\u9FD5a-zA-Z]+)")  # the method of cutting text by punctuation
    contents, labels = [], []
    with open(filename, 'r',encoding='utf-8') as csvfile:
        lines = csv.reader(csvfile)     # 读取csv并返回一个迭代器，该迭代器 每一项 都是一行CSV数据对应的 列表。可以看成是个列表嵌套列表的对象
        for line in lines:      # line是列表，存储的是[推文文本,推文标签....]后面存了什么不确定
            content = []
            label = line[2]     # 将推文标签赋予label变量
            text = line[1]      # 推文文本存在text中
            blocks = text.split(' ')    # 将text中存储的单条推文文本用空格为分隔符将单词分隔开来
            for block in blocks:
                content.append(block)   # 存储单条推文中出现的单词，下一轮循环清空，是列表
            labels.append(label)
            contents.append(content)    # list.append(list)，可以看成是列表的嵌套，列表里的第一个列表存储第一句推文里的所有单词，以此类推。会有重复单词
    return labels, contents


def read_emb_file(filename):
    """
    Args:
        filename: trian_filename, test_filename, val_filename
    Returns:
        two list where the first is lables and the second is contents cut by jieba

    """
    contents = []
    f = open(filename, 'r')
    lines = f.readlines()#将整个文本全部读出并输出一个列表
    for line in lines:#逐行读取
        text = line
        try:
            text = text.split()
            word = []
            for te in text:
                word.append(te)
            contents.append(word)   # 整个文本的单词
        except:
            pass
    print('read file success')
    return contents


def build_vocab(filename, vocab_dir, vocab_size):    # vocab size?
    """
    Args:
        filename: trian_filename,test_filename,val_filename
        vocab_dir: path of vocab_filename
        vocab_size: number of vocabulary
    Returns:
        writting vocab to vocab_filename

    """
    all_data = []
    data = read_emb_file(filename)      # 调用函数read_emb_file，该函数返回的是推文文本所有的单词

    for content in data:
        all_data.extend(content)

    counter = Counter(all_data)     # 实现统计计数，统计列表里每个单词出现的次数
    count_pairs = counter.most_common(50000)     # 找出出现频率最高的前vocab_size-1个词，返回元组，包括词以及该词的出现次数
    # 这里count_pairs = (word, count)
    words, _ = list(zip(*count_pairs))      # 元组前加*是将列表解开成两个独立的参数，将元组转为列表
    print('vocab length:', len(words))
    # 添加<PAD>来占第一个位置，我也不知道为什么要进行这一步操作
    words = ['<PAD>']+list(words)
    with codecs.open(vocab_dir, 'w') as f:
        f.write('\n'.join(words)+'\n')
    # 调用后产生text_model.py中的vocab_filename


def read_vocab(vocab_dir):
    """
    Args:
        filename: path of vocab_filename
    Returns:
        words: a list of vocab
        word_to_id: a dict of word to id
    获取词汇表,包括单词以及其对应的索引
    """
    words = codecs.open(vocab_dir, 'r').read().strip().split('\n')
    word_to_id = dict(zip(words, range(len(words))))
    return words, word_to_id


def read_category():  # load category
    """
    Args:
        None
    Returns:
        categories: a list of label
        cat_to_id: a dict of label to id
    读取分类目录
    """
    # categories = ['1', '2', '3', '4']   # 1.directly  2.in-directly  3.personal  4.others
    categories = ['1','2','3']      # 1.flooded  2.personal  3.others
    # categories=['1','2']  # 1.informative  2.non-informative
    cat_to_id = dict(zip(categories, range(len(categories))))   # range从0开始
    # cat_to_id = {1, '0'; 2, '1'; 3, '2'; 4, '3'}
    return categories, cat_to_id


def process_file(filename, word_to_id, cat_to_id, max_length=600):
    """
    Args:
        filename:train_filename or test_filename or val_filename
        word_to_id:get from def read_vocab()
        cat_to_id:get from def read_category()
        max_length:allow max length of sentence
    Returns:
        x_pad: sequence data from  preprocessing sentence
        y_pad: sequence data from preprocessing label
    将文件转为id表示
    """
    labels, contents = read_file(filename)  # loading training data, filename = training data_ file name
    data_id, label_id = [], []
    for i in range(len(contents)):
        # 单词索引.将每个文本内容中的单词映射到其在word_to_id字典中的ID
        data_id.append([word_to_id[x] for x in contents[i] if x in word_to_id])  #只对contents[i]中的单词存在于word_to_id字典中的单词进行操作，word_to_id[x]将每个单词x映射到其在word_to_id字典中的ID值
        # 将单词其标签映射到其在cat_to_id字典中的ID
        label_id.append(cat_to_id[labels[i]])
    # 使用keras.preprocessing.sequence.pad_sequences函数将所有文本内容填充/截断为相同的长度max_length。padding=post指在序列后面填充。truncating指截断的方式，post表示从序列后面截断
    x_pad = kr.preprocessing.sequence.pad_sequences(data_id, max_length, padding='post', truncating='post')
    # 使用keras.utils.to_categorical函数将所有标签转换为二进制类别矩阵
    y_pad = kr.utils.to_categorical(label_id)
    return x_pad, y_pad


def batch_iter(x, y, batch_size=64):
    """
    Args:
        x: x_pad get from def process_file()
        y:y_pad get from def process_file()
    Yield:
        input_x,input_y by batch size
    生成批次数据
    """

    data_len = len(x)
    num_batch = int((data_len - 1) / batch_size) + 1    # 按照batch_size对数据进行分割会有几个batch

    indices = np.random.permutation(np.arange(data_len))  # 使用numpy.random.permutation函数生成一个随机排列的索引列表，以打乱数据的顺序
    # 函数使用这个随机排列的索引列表来对输入数据和标签数据进行打乱，以便在每次迭代中选择不同的数据。
    x_shuffle = x[indices]
    y_shuffle = y[indices]

    # 函数使用for循环和yield语句逐批次地生成训练数据，每个批次的大小为batch_size
    for i in range(num_batch):
        start_id = i * batch_size
        end_id = min((i + 1) * batch_size, data_len)
        yield x_shuffle[start_id:end_id], y_shuffle[start_id:end_id]


def export_word2vec_vectors(vocab, word2vec_dir, trimmed_filename):  # vocab to vec!!!
    """
    Args:
        vocab: word_to_id
        word2vec_dir: file path of have trained word vector by word2vec
        trimmed_filename: file path of changing word_vector to numpy file
    Returns:
        save vocab_vector to numpy file
    将训练好的Word2Vec模型中的词向量保存为numpy数组
    """
    file_r = codecs.open(word2vec_dir, 'r', encoding='utf-8')  # 打开存储Word2Vec模型的文件
    line = file_r.readline()  # 每次读出一行内容，即读取整个文件所有行，保存在一个列表(list)变量中，每行作为一个元素
    voc_size, vec_dim = map(int, line.split(' '))  # 获取词汇表大小和词向量维度
    embeddings = np.zeros([len(vocab), vec_dim])  # 创建一个全零矩阵
    line = file_r.readline()
    while line:
        # 逐行读取Word2Vec模型文件中的每个单词和其对应的词向量，并使用vocab字典将每个单词映射到其在embeddings矩阵中的位置，并将其对应的词向量存储在embeddings矩阵中
        try:
            items = line.split(' ')
            word = items[0]
            vec = np.asarray(items[1:], dtype='float32')
            if word in vocab:
                word_idx = vocab[word]      # 单词索引
                embeddings[word_idx] = np.asarray(vec)      # 单词向量
        except:
            pass
        line = file_r.readline()
    # 使用numpy.savez_compressed函数将embeddings矩阵保存为numpy数组
    np.savez_compressed(trimmed_filename, embeddings=embeddings)


def get_training_word2vec_vectors(filename):
    """
    Args:
        filename:numpy file
    Returns:
        data["embeddings"]: a matrix of vocab vector
    """
    # 从指定路径加载numpy数组，并将词向量矩阵存储在变量data["embeddings"]中。然后，函数返回data["embeddings"]作为词向量矩阵。
    with np.load(filename) as data:
        return data["embeddings"]



# filename = './data/Embedding_vocab data/Embedding_text.csv'
# vocab_dir = './data/vocab.txt'
# vocab_size = 1000000
# build_vocab(filename, vocab_dir, vocab_size)
# words, word_to_id = read_vocab(vocab_dir)
# print(len(words))
