from __future__ import print_function

import numpy as np
import fasttext
import tensorflow as tf

from keras.layers import Dense, Input, Flatten, Reshape, concatenate, Dropout,BatchNormalization
from keras.layers import Conv1D, Conv2D, MaxPooling1D, MaxPooling2D, Embedding
from keras.layers import LSTM, Bidirectional
from keras.models import Model
from keras import optimizers
from keras import regularizers
from keras.regularizers import l2

import sys
from text_processing_util import TextProcessing


## sentence CNN by Y.Kim
def kimCNN(EMBEDDING_DIM, MAX_SEQUENCE_LENGTH, MAX_NB_WORDS, embeddings_index, word_index, labels_index):
    """
    Convolution neural network model for sentence classification.

    Parameters
    ----------
    EMBEDDING_DIM: Dimension of the embedding space.
    MAX_SEQUENCE_LENGTH: Maximum length of the sentence.
    MAX_NB_WORDS: Maximum number of words in the vocabulary.
    embeddings_index: A dict containing words and their embeddings.
    word_index: A dict containing words and their indices.
    labels_index: A dict containing the labels and their indices.

    Returns
    -------
    compiled keras model
    """

    # 根据预训练的词向量矩阵构建embedding层
    print('Preparing embedding matrix.')
    num_words = min(MAX_NB_WORDS, len(word_index)+1)    # 这里num_words=len(word_index)，即6582。len(word_index)+1表示单词数加1是因为Keras要求单词索引从1开始，而不是从0开始
    embedding_matrix=np.zeros((num_words,EMBEDDING_DIM))
    for word, i in word_index.items():    # items()把字典中每对 key 和 value 组成一个元组，并把这些元组放在列表中返回。
        # i是从1到6582
        if i >= MAX_NB_WORDS:
            continue
        embedding_vector = embeddings_index.get(word)   # 从预训练的词向量字典embeddings_index中获取该单词的词向量
        if embedding_vector is not None:
            # words not found in embedding index will be all-zeros.
            embedding_matrix[i] = embedding_vector

    embedding_layer = Embedding(num_words,  # input_dim，表词汇量大小
                                EMBEDDING_DIM,  # output_dim，表单词映射的向量维数
                                weights=[embedding_matrix],
                                input_length=MAX_SEQUENCE_LENGTH,
                                trainable=True)

    # 定义卷积神经网络模型
    print('Training model.')
    sequence_input = Input(shape=(MAX_SEQUENCE_LENGTH,))     # 定义输入层，dtype='int32'表示输入数据的类型为整数
    embedded_sequences = embedding_layer(sequence_input)
    print(embedded_sequences.shape)


    # add first conv filter
    embedded_sequences = Reshape((MAX_SEQUENCE_LENGTH, EMBEDDING_DIM, 1))(embedded_sequences)

    x = Conv2D(100, (5, EMBEDDING_DIM), activation='relu',kernel_regularizer=l2(0.1))(embedded_sequences)
    x = MaxPooling2D((MAX_SEQUENCE_LENGTH - 5 + 1, 1))(x)

    # add second conv filter.
    y = Conv2D(100, (6, EMBEDDING_DIM), activation='relu',kernel_regularizer=l2(0.1))(embedded_sequences)
    y = MaxPooling2D((MAX_SEQUENCE_LENGTH - 6 + 1, 1))(y)

    # add third conv filter.
    z = Conv2D(100, (7, EMBEDDING_DIM), activation='relu',kernel_regularizer=l2(0.1))(embedded_sequences)
    # z=BatchNormalization()(z)
    # z=Dropout(0.5)(z)
    z = MaxPooling2D((MAX_SEQUENCE_LENGTH - 7 + 1, 1))(z)
    # Conv2D(filters,kernel_size,strides,padding,activation,use_bias=True)

    # alpha = concatenate([x,y,z])
    alpha = tf.concat([x, y, z], 3)

    # flatted the pooled features.
    alpha = Flatten()(alpha)

    # dropout
    alpha = Dropout(0.5)(alpha)

    # predictions
    preds = Dense(len(labels_index), activation='softmax')(alpha)

    # build model
    model = Model(sequence_input, preds)
    # adadelta = optimizers.Adadelta(learning_rate=0.005,decay=1e-4)

    # global_step=tf.Variable(0)
    # learning_rate=tf.train.exponential_decay(0.1,global_step,1000,0.98)
    # opt=tf.train.GradientDescentOptimizer(learning_rate).minimize(cose,\global_step=global_step)
    #opt=optimizers.Adam(learning_rate=0.1,regularizers=L1(0.1))

    model.compile(loss=tf.keras.losses.BinaryCrossentropy(),
                  optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3,weight_decay=0.001),
                  metrics=['acc'])
    # loss='binary_crossentropy'
    # loss='categorical_crossentropy'  #多分类

    # optimizer=tf.keras.optimizers.SGD(lr=0.1)
    # optimizer=tf.keras.optimizers.Adam(learning_rate=0.001)
    # optimizer=tf.keras.optimizers.Adadelta(learning_rate=0.01)
    # optimizer=tf.keras.optimizers.Adagrad(learning_rate=0.002)

    return model
