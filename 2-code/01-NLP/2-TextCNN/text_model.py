#encoding:utf-8
import tensorflow as tf


class TextConfig():
    '''
        配置参数
    '''
    embedding_size = 600      # dimension of word embedding
    # vocab_size = 300000         # number of vocabulary  ？？
    vocab_size = 6085
    pre_trianing = None       # use vector_char trained by word2vec

    seq_length = 150          # max length of sentence
    num_classes = 3           # number of labels
                              # 1.informative(direct)  2.informative(indirect)  3.personal only  4.others
                              # 1.flooded  2.personal  3.others
                              # 1.informative 2.non-informative

    num_filters = 128         # number of convolution kernel
    filter_sizes = [6, 7, 8]  # size of convolution kernel

    keep_prob = 0.5           # droppout
    lr = 1e-3                 # learning rate
    lr_decay = 0.9            # learning rate decay
    clip = 6.0                # gradient clipping threshold
    l2_reg_lambda = 0.01      # l2 regularization lambda

    num_epochs = 10            # epochs
    batch_size = 64           # batch_size
    print_per_batch = 10      # print result


    # train_filename = r'D:\huangheng\NLP\paper1\1-HOUSTON FLOODING\3-HOUSTON TWITS\2tags\train.csv'        # train data
    # test_filename = r'D:\huangheng\NLP\paper1\1-HOUSTON FLOODING\3-HOUSTON TWITS\2tags\test.csv'          # test data
    # val_filename = r'D:\huangheng\NLP\paper1\1-HOUSTON FLOODING\3-HOUSTON TWITS\2tags\val.csv'            # validation data

    train_filename = r'C:\Users\Admin\Desktop\洪水识别\1-data\01-Tweets\2-label\Houston.train.csv'
    test_filename = r'C:\Users\Admin\Desktop\洪水识别\1-data\01-Tweets\2-label\Houston.test.csv'
    val_filename = r'C:\Users\Admin\Desktop\洪水识别\1-data\01-Tweets\2-label\Houston.val.csv'
    vocab_filename = r'C:\Users\Admin\Desktop\洪水识别\1-data\01-Tweets\2-label\vocab68243.txt'           # vocabulary (use existing vocab) / if not exist, then build         运行loader.py的build_vocab函数产生
    vector_word_filename = r'C:\Users\Admin\Desktop\洪水识别\1-data\01-Tweets\vector_word.txt'    # vector_word trained by word2vec/fasttext     运行train_fasttext.py产生
    vector_word_npz = r'C:\Users\Admin\Desktop\洪水识别\1-data\01-Tweets\vector_word_4class.npz'                                  # save vector_word to numpy file
    predict_filename = r'C:\Users\Admin\Desktop\洪水识别\1-data\01-Tweets\Houston2017Loc_fullcleaning test_2class.csv'          # predict file name
    predict_savefile = r'C:\Users\Admin\Desktop\洪水识别\1-data\01-Tweets\Houston2017Predic_test_2class.csv'                   # save predicted file



class TextCNN(object):
    '''文本分类，CNN模型'''
    def __init__(self, config):
        self.config = config

        # 文本序列的整数编码
        self.input_x = tf.placeholder(tf.int32, shape=[None, self.config.seq_length], name='input_x')
        # tf.placeholder创建占位符变量，当我们在训练或测试时执行它时，我们将其提供给网络。
        # 第二个参数是输入张量的形状。None意味着该维度的长度可以是任何东西。在我们的例子中，第一个维度是批量大小，使用None允许网络处理任意大小的批量

        # 输入文本的真实标签
        self.input_y = tf.placeholder(tf.float32, shape=[None, self.config.num_classes], name='input_y')

        # 表示dropout层的保留概率
        self.keep_prob = tf.placeholder(tf.float32, name='dropout')

        # 记录网络训练的步数，初始化为0，并将其设置为不可训练，即在训练过程中不会更新该变量的值。
        self.global_step = tf.Variable(0, trainable=False, name='global_step')

        # 记录L2正则化损失
        self.l2_loss = tf.constant(0.0)

        self.cnn()

    def cnn(self):
        '''CNN模型'''
        # 词向量映射
        with tf.device('/cpu:0'):  # 强制在 CPU 上执行操作

            # 即将词向量矩阵初始化为预训练的词向量，这样可以使得模型的表现更好，形状为[词汇量,600]
            self.embedding = tf.get_variable("embeddings", shape=[self.config.vocab_size, self.config.embedding_size],
                                             initializer=tf.constant_initializer(self.config.pre_trianing))

            # 将输入的文本序列self.input_x转化为词向量表示。首先使用词嵌入矩阵self.embedding查找每个单词对应的词向量，然后将这些词向量拼接成一个张量self.embedding_inputs，形状为[300000,600,]
            self.embedding_inputs = tf.nn.embedding_lookup(self.embedding, self.input_x)  #tf.nn.embedding_lookup创建实际的嵌入操作，嵌入操作的结果是形成2维张量

            # 为了适应卷积层的输入格式，使用tf.expand_dims函数在张量的最后一维上增加一个维度
            self.embedding_inputs_expanded = tf.expand_dims(self.embedding_inputs, -1)
            # [batch_size, sequence_length, embedding_size, 1]

        with tf.name_scope('cnn'): # tf.name_scope创建一个名为“cnn”的名字作用域
            # CNN layer
            pooled_outputs = []

            # 循环遍历卷积核的大小
            for i, filter_size in enumerate(self.config.filter_sizes):  # enumerate()同时获取索引和值

                # 对于每个卷积核，创建一个名为conv-maxpool-%s的名字作用域，在该名字作用域内，定义卷积层、ReLU层和最大池化层
                with tf.name_scope("conv-maxpool-%s" % filter_size):
                    filter_shape = [filter_size, self.config.embedding_size, 1, self.config.num_filters]

                    # 权重
                    W = tf.Variable(tf.truncated_normal(filter_shape, stddev=0.1), name="W")
                    # 创建了一个形状为filter_shape的张量并赋给W。这个张量使用tf.truncated_normal()函数生成，该函数返回一个具有正态分布值的张量，其中值的范围被截断在两个标准差之内。这意味着所有值都在平均值的两个标准差之内，并且非常接近于零
                    # 参数stddev指定生成的值的标准差，这里设置为0.1。这意味着生成的值非常接近于零，但有一些随机噪声。这个随机噪声可以帮助提高模型的泛化能力，从而提高其在新数据上的性能。
                    # 变量W表示卷积神经网络的权重，它将在训练期间进行优化以提高模型的准确性。

                    # 偏置项
                    b = tf.Variable(tf.constant(0.1, shape=[self.config.num_filters]), name="b")
                    # 创建了一个形状为[self.config.num_filters]的张量，并将其赋值给名为b的变量
                    # self.config.num_filters是一个整数变量，表示卷积层过滤器的数量，这里为128
                    # 这个张量使用tf.constant()函数生成，该函数返回一个具有常量值的张量，这里常量的值是0.1。

                    # conv2d操作需要一个 4 维张量，其维度对应于 batch、width、height 和 channel
                    # 卷积层
                    conv = tf.nn.conv2d(
                        self.embedding_inputs_expanded,                   # 输入张量
                        W,                                                # 权重
                        strides=[1, 1, 1, 1],                             # 步长
                        padding="VALID",                                  # 填充方式，padding为VALID表示不进行填充操作。意味着输出特征图的大小将根据卷积核的大小和步长而变化
                        name="conv")
                    # 输入形状：[batch_size, sequence_length, embedding_size, 1]
                    # 输出形状：[batch_size, sequence_length - filter_size + 1, 1, num_filters]
                    # name参数是可选的，用于为操作指定一个名称，以便在TensorFlow图中进行识别和调试。

                    # relu层
                    h = tf.nn.relu(tf.nn.bias_add(conv, b), name="relu")
                    # 使用tf.nn.bias_add()函数将卷积操作的结果conv与偏置b相加，并将结果传递给tf.nn.relu()函数进行ReLU操作
                    # 输出形状：[batch_size, sequence_length - filter_size + 1, 1, num_filters]的

                    # 最大池化层
                    pooled = tf.nn.max_pool(
                        h,                                                              # 输入张量
                        ksize=[1, self.config.seq_length - filter_size + 1, 1, 1],      # 池化窗口大小
                        #表示在宽度和通道上不进行池化操作，在高度上使用大小为seq_length - filter_size + 1的池化窗口进行池化操作。最大池化层的输出形状为(batch_size, 1, 1, num_filters)

                        strides=[1, 1, 1, 1],                                           # 步长
                        padding='VALID',                                                # 填充方式
                        name="pool")                                                    # 名称

                    pooled_outputs.append(pooled)

            num_filters_total = self.config.num_filters * len(self.config.filter_sizes)
            self.h_pool = tf.concat(pooled_outputs, 3)  # 将所有卷积核的最大池化层的输出拼接在一起
            self.outputs = tf.reshape(self.h_pool, [-1, num_filters_total])  # 改变张量形状

        with tf.name_scope("dropout"):
            # 在经历所有池化层后添加一个dropout
            # 以概率1 - keep_prob随机将输入张量的某些元素设置为0，以防止过拟合
            self.final_output = tf.nn.dropout(self.outputs, self.keep_prob)

        with tf.name_scope('output'):
            # 对dropout层的结果进行分类

            # 全连接层的权重矩阵
            fc_w = tf.get_variable('fc_w', shape=[self.final_output.shape[1].value, self.config.num_classes],
                                   initializer=tf.contrib.layers.xavier_initializer())
            # tf.contrib.layers.xavier_initializer函数是一种权重初始化方法，用于初始化权重矩阵，以使得每个神经元的输出方差尽可能相等
            # self.final_output.shape[1].value是卷积层输出张量的形状中的第二个维度，表示特征图的数量

            # 全连接层的偏置向量，所有元素初始化为0.1
            fc_b = tf.Variable(tf.constant(0.1, shape=[self.config.num_classes]), name='fc_b')

            # 使用tf.matmul函数计算全连接层的输出
            self.logits = tf.matmul(self.final_output, fc_w) + fc_b

            # 使用tf.nn.softmax函数对全连接层的输出进行softmax操作，得到预测概率，即每个类别的概率分布。
            self.prob = tf.nn.softmax(self.logits)                             # something got wrong here

            # 使用tf.argmax函数找到预测概率最大的类别，作为预测结果
            self.y_pred_cls = tf.argmax(self.logits, 1, name='predictions')

        with tf.name_scope('loss'):
            # 损失函数，交叉熵，L2正则化
            # 使用tf.nn.softmax_cross_entropy_with_logits函数计算模型输出self.logits和真实标签self.input_y之间的交叉熵损失
            cross_entropy = tf.nn.softmax_cross_entropy_with_logits(logits=self.logits, labels=self.input_y)
            # tf.nn.l2_loss函数计算全连接层参数fc_w和fc_b的L2正则化损失，并将结果累加到变量self.l2_loss中
            self.l2_loss += tf.nn.l2_loss(fc_w)
            self.l2_loss += tf.nn.l2_loss(fc_b)
            # 将交叉熵损失和L2正则化损失加权求和，并将权重系数self.config.l2_reg_lambda作为L2正则化的系数
            self.loss = tf.reduce_mean(cross_entropy) + self.config.l2_reg_lambda * self.l2_loss
            # 将交叉熵损失的平均值作为最终损失，并将其存储在变量self.loss中
            self.loss = tf.reduce_mean(cross_entropy)

        with tf.name_scope('optimizer'):
            # 优化器
            optimizer = tf.train.AdamOptimizer(self.config.lr)
            gradients, variables = zip(*optimizer.compute_gradients(self.loss))
            gradients, _ = tf.clip_by_global_norm(gradients, self.config.clip)

            self.optim = optimizer.apply_gradients(zip(gradients, variables), global_step=self.global_step)

        with tf.name_scope('accuracy'):
            # 准确率
            correct_pred = tf.equal(tf.argmax(self.input_y, 1), self.y_pred_cls)
            self.acc = tf.reduce_mean(tf.cast(correct_pred, tf.float32))


