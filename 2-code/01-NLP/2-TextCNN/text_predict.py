#encoding:utf-8
from text_model import *
from loader import *
import tensorflow as tf
import keras as kr
import os
import numpy as np
import re
import heapq
import codecs
import csv

# 预测推文文本类别

def predict(sentences):
    '''
        用于对输入的文本序列进行预测，并返回预测结果
        参数sentences，表示待预测的文本序列
    '''
    with tf.device('/cpu:0'):
        config = TextConfig()
        config.pre_trianing = get_training_word2vec_vectors(config.vector_word_npz)     # 调用loader.py的get_training_word2vec_vectors函数
        model = TextCNN(config)
        save_dir = './checkpoints/textcnn'
        print(save_dir)
        save_path = os.path.join(save_dir, 'best_validation1')   # 将模型的保存路径和文件名拼接成完整的保存路径，并打印出来
        print(save_path)

        _, word_to_id = read_vocab(config.vocab_filename)   # 调用read_vocab函数获取词汇表中每个词汇与其对应的编号之间的映射关系
        input_x = process_file(sentences, word_to_id, max_length=config.seq_length)     # 将输入的文本序列转换成能够输入神经网络模型进行预测的序列
        print(f"输入数据形状: {input_x.shape}")
        
        labels = {0: '1',
                1: '2',
                2: '3'
                }    # 用于将模型输出的类别编号映射成类别标签

        feed_dict = {
            model.input_x: input_x,
            model.keep_prob: 1.0,
        }   # 用于将输入数据传入模型中进行预测
        print("feed_dict['input_x'] 类型:", type(feed_dict[model.input_x]))
        print("feed_dict['input_x'] 形状:", feed_dict[model.input_x].shape)


        session = tf.Session()
        session.run(tf.global_variables_initializer())
        print("TensorFlow 会话初始化完成")  

        saver = tf.train.Saver()
        try:
            saver.restore(sess=session, save_path=save_path)
            print("模型恢复成功！")
        except Exception as e:
            print("模型恢复失败:", e)
            return []
        # saver.restore(sess=session, save_path=save_path)    # 使用saver.restore方法从指定路径中恢复模型的参数

        small_feed_dict = {
            model.input_x: feed_dict[model.input_x][:1000],  # 只取前1000条数据预测
            model.keep_prob: 1.0  # 确保dropout为1.0，预测时不使用dropout
        }

        try:
            y_prob = session.run(model.prob, feed_dict=small_feed_dict)
            print("模型预测输出:", y_prob)
        except Exception as e:
            print("发生错误:", e)
            return []


        # print("🔍 检查 model.prob:", model.prob)
        # small_feed_dict = {model.input_x: feed_dict[model.input_x][:1000]} 



        # try:
        #     y_prob = session.run(model.prob, feed_dict=small_feed_dict)
        #     print("模型预测输出:", y_prob)
        # except Exception as e:
        #     print("发生错误:", e)


        # y_prob = session.run(model.prob, feed_dict=feed_dict)   # 使用model.prob方法对输入数据进行预测，并将预测结果转换为列表形式
        print("模型预测输出:", y_prob)
        y_prob = y_prob.tolist()
        cat = []
        for prob in y_prob:
        # 遍历预测结果中的每个元素，找到概率最大的类别编号，并使用labels字典将其映射成对应的类别标签，并将结果添加到cat列表中
            top2 = list(map(prob.index, heapq.nlargest(1, prob)))
            cat.append(labels[top2[0]])
        tf.reset_default_graph()
        return cat


def sentence_cut(sentences):
    """
    Args:
        sentence: a list of text need to segment    待处理的文本序列
    Returns:
        seglist:  a list of sentence cut by jieba

    """
    # sentence to words

    # re_han = re.compile(u"([\u4E00-\u9FD5a-zA-Z0-9+#&\._%]+)")  # the method of cutting text by punctuation
    seglist = []    # 用以存储分词结果
    for sentence in sentences:
        words = []
        blocks = sentence.split(' ')    # 以空格分块
        for blk in blocks:
            words.append(blk)
        seglist.append(words)
    return seglist


def process_file(sentences, word_to_id, max_length=150):
    """
    Args:
        sentence: a text need to predict   待处理的文本序列
        word_to_id:get from def read_vocab()   词汇表中每个词汇与其对应的编号之间的映射关系
        max_length:allow max length of sentence   序列的最大长度
    Returns:
        x_pad: sequence data from  preprocessing sentence

    """
    data_id = []
    seglist = sentence_cut(sentences)    # 对输入的文本序列进行分词处理
    for i in range(len(seglist)):
        data_id.append([word_to_id[x] for x in seglist[i] if x in word_to_id])
    x_pad = kr.preprocessing.sequence.pad_sequences(data_id, max_length)    # 对data_id列表中的每个子列表进行填充，使其长度均为max_length
    return x_pad


def read_vocab(vocab_dir):
    """
    读取指定路径下的词汇表文件，并返回其中的词汇列表和词汇与其对应的编号之间的映射关系
    Args:
        filename:path of vocab_filename
    Returns:
        words: a list of vocab
        word_to_id: a dict of word to id

    """
    # vocab_dir表示待读取的词汇表文件的路径。
    words = codecs.open(vocab_dir, 'r').read().strip().split('\n')

    # 使用dict函数将元组转换为字典，生成表示词汇与其对应编号的word_to_id变量
    word_to_id = dict(zip(words, range(len(words))))
    return words, word_to_id


def get_training_word2vec_vectors(filename):
    """
    用于加载预训练的词向量文件，并返回其中的词向量矩阵
    Args:
        filename:numpy file
    Returns:
        data["embeddings"]: a matrix of vocab vector
    """
    with np.load(filename) as data:     # 使用np.load函数加载指定路径下的预训练词向量文件，并将其保存到data变量中
        return data["embeddings"]       # 返回data字典中的名为"embeddings"的键所对应的值，即词向量矩阵


if __name__ == '__main__':
    # print('predict random five samples in test data.... ')
    # import random
    # sentences = []
    # labels = []
    # with codecs.open('./data/cnews.test.txt', 'r', encoding='utf-8') as f:
    #     sample = random.sample(f.readlines(), 5)
    #     for line in sample:
    #         try:
    #             line = line.rstrip().split('\t')
    #             assert len(line) == 2
    #             sentences.append(line[1])
    #             labels.append(line[0])
    #         except:
    #             pass
    # cat = predict(sentences)
    # for i, sentence in enumerate(sentences,0):
    #     print('----------------------the text-------------------------')
    #     print(sentence[:50]+'....')
    #     print('the orginal label:%s' % labels[i])
    #     print('the predict label:%s' % cat[i])


    # 输入csv（ID+TEXT），输出csv（ID+CLASS）
    print('predict 2017 Houston flood dataset...')
    config = TextConfig()   # 调用text_model.py中的类，用于加载模型配置参数

    # 初始化句子列表和ID列表
    sentences = []
    twiID = []
    latitude = []
    longitude = []


    # 打开待预测的文件并读取数据
    print('Opening predict file...')
    # predict_filename = './data/Predict data/Houston2017_clean_test.csv'  # predict file name
    # predict_savefile = './data/Predict data/Houston2017_predict_test.txt'
    predict_filename = r'C:\Users\Admin\Desktop\clean_ori.csv'
    predict_savefile = r'C:\Users\Admin\Desktop\predict.txt'

    # folder_path = r'D:\huangheng\NLP\paper1\2-code\TextCNNcode_from_shijie\code\data\Predict data\cut_file'
    # for filename in os.listdir(folder_path):
    #     predict_filename = os.path.join(folder_path, filename)
    with open(predict_filename,encoding='utf-8') as pfile:
        lines = csv.reader(pfile)
        for line in lines:
            text = line[1]      # 获取文本
            # real_cato = line[1]
            id = line[0]    # 获取ID
            lat = line[2]   # 获取维度
            lon = line[3]   # 获取经度
            try:
            # words = text.split(' ')
                sentences.append(text)  # 将文本添加到句子列表中
                twiID.append(id)    # 将ID添加到ID列表中
                latitude.append(lat)    # 将维度添加到列表中
                longitude.append(lon)
            except:
                pass
        print('Data loading success')   # 加载数据成功
        cato = predict(sentences)   # 对句子进行预测
        print(f"预测结果长度: {len(cato)}")  # 确保预测结果不为空
        print(f"预测前5个结果: {cato[:5]}") 
    # newlines = [sentences, twiID, cato]
    print('opening writing file....')
    pfile.close()

    f = open(predict_savefile, 'a', encoding='utf-8')
    i = 0
    for item in cato:
        # 遍历预测结果，将ID、推文和预测类别写入文件
        newline = str(twiID[i]) + ',' + sentences[i] + ',' + str(item) + ',' + str(longitude[i]) + ',' + str(latitude[i])
        print(newline)
        f.writelines(newline)
        f.writelines('\n')
        i += 1
    f.close()

    # with open(config.predict_savefile, 'a') as savefile:
    #     writer = csv.writer(savefile)
    #     for newline in newlines:
    #         print(newline)
    #         writer.writerow(newline)
    # savefile.close()


