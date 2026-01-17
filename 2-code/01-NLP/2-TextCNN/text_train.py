#encoding:utf-8
from __future__ import print_function
from text_model import *
from loader import *
from sklearn import metrics
import sys
import os
import time
from datetime import timedelta


def evaluate(sess, x_, y_):
    # 评估TextCNN在数据集（训练、验证、测试集）上的性能
    # x_和y_分别是数据集的输入和标签
    data_len = len(x_)  # 计算数据集的样本数量
    batch_eval = batch_iter(x_, y_, 128)    # 将验证集划分成若干个大小为128的batch，使用batch_iter函数实现（调用与loader.py）
    total_loss = 0.0
    total_acc = 0.0
    for x_batch, y_batch in batch_eval:
        # 构造feed_dict，将输入数据和标签传入模型，并设置dropout的keep_prob为1.0，表示不进行dropout操作
        batch_len = len(x_batch)
        feed_dict = feed_data(x_batch, y_batch, 1.0)

        # 使用sess.run函数运行模型的损失函数model.loss和准确率model.acc，并记录每个batch的损失和准确率
        loss, acc = sess.run([model.loss, model.acc], feed_dict=feed_dict)

        # 将所有batch的损失和准确率加权平均，得到验证集上的平均损失和平均准确率
        total_loss += loss * batch_len
        total_acc += acc * batch_len

    return total_loss / data_len, total_acc / data_len


def feed_data(x_batch, y_batch, keep_prob):
    # 构造TextCNN模型的输入数据
    feed_dict = {
        model.input_x: x_batch, #x_batch：一个二维的numpy数组，表示文本经过处理后的输入数据，形状为(batch_size, sequence_length)
        model.input_y: y_batch, #y_batch：一个二维的numpy数组，表示文本的标签，形状为(batch_size, num_classes)
        model.keep_prob: keep_prob  #keep_prob：一个实数，表示dropout操作中保留神经元的概率
    }
    return feed_dict


def train():
    # 训练TextCNN的主函数

    #配置TensorBoard和Saver，用以记录训练过程和保存模型
    print("Configuring TensorBoard and Saver...")
    tensorboard_dir = './tensorboard/textcnn'
    save_dir = './checkpoints/textcnn'
    if not os.path.exists(tensorboard_dir):
        os.makedirs(tensorboard_dir)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    save_path = os.path.join(save_dir, 'best_validation1')

    # 加载训练集和验证集数据
    print("Loading training and validation data...")
    start_time = time.time()
    x_train, y_train = process_file(config.train_filename, word_to_id, cat_to_id, config.seq_length)    # proces_file为调用函数（loader.py）
    x_val, y_val = process_file(config.val_filename, word_to_id, cat_to_id, config.seq_length)
    print("Time cost: %.3f seconds...\n" % (time.time() - start_time))

    # 定义TensorBoard的summary，用于记录训练过程中的损失和准确率
    tf.summary.scalar("loss", model.loss)
    tf.summary.scalar("accuracy", model.acc)
    merged_summary = tf.summary.merge_all()
    writer = tf.summary.FileWriter(tensorboard_dir)
    saver = tf.train.Saver()

    # 创建TensorFlow的会话，初始化全局变量，并将图形写入TensorBoard
    session = tf.Session()
    session.run(tf.global_variables_initializer())
    writer.add_graph(session.graph)

    # 进行训练和评估
    print('Training and evaluating...')
    best_val_accuracy = 0
    last_improved = 0  # record global_step at best_val_accuracy
    require_improvement = 50  # break training if not having improvement over 1000 iter
    flag = False

    for epoch in range(config.num_epochs):
        # 训练过程分为若干个epoch，每个epoch将训练集分成若干个batch，使用batch_iter函数实现
        batch_train = batch_iter(x_train, y_train, config.batch_size)
        start = time.time()
        print('Epoch:', epoch + 1)
        for x_batch, y_batch in batch_train:
            # 针对每个batch，构造feed_dict，将输入数据和标签传入模型，并设置dropout的keep_prob为config.keep_prob
            feed_dict = feed_data(x_batch, y_batch, config.keep_prob)
            _, global_step, train_summaries, train_loss, train_accuracy = session.run([model.optim, model.global_step,
                                                                                    merged_summary, model.loss,
                                                                                    model.acc], feed_dict=feed_dict)    # 使用sess.run函数运行模型
            if global_step % config.print_per_batch == 0:
                # 如果当前步数global_step是config.print_per_batch的倍数，则进行验证集上的评估，并记录TensorBoard的summary
                end = time.time()
                val_loss, val_accuracy = evaluate(session, x_val, y_val)
                writer.add_summary(train_summaries, global_step)

                # If improved, save the model
                if val_accuracy > best_val_accuracy:
                    saver.save(session, save_path)
                    best_val_accuracy = val_accuracy
                    last_improved=global_step
                    improved_str = '*'
                else:
                    improved_str = ''
                print("step: {},train loss: {:.3f}, train accuracy: {:.3f}, val loss: {:.3f}, val accuracy: {:.3f},training speed: {:.3f}sec/batch {}\n".format(
                        global_step, train_loss, train_accuracy, val_loss, val_accuracy,
                        (end - start) / config.print_per_batch,improved_str))
                start = time.time()

            # 早停
            if global_step - last_improved > require_improvement:
                print("No optimization over 500 steps, stop training")
                flag = True
                break
        if flag:
            break
        # 每个epoch结束后，将学习率config.lr按照config.lr_decay的比例进行衰减
        config.lr *= config.lr_decay


if __name__ == '__main__':
    print('Configuring CNN model...')
    config = TextConfig()  # load CNN parameters
    filenames = [config.train_filename, config.test_filename, config.val_filename]   # load training file
    # vocabdata_filename = './data/Embedding_vocab data/Embedding_text.csv'
    vocabdata_filename = r'C:\Users\Admin\Desktop\洪水识别\1-data\01-Tweets\2-label\Houston.train.csv' 
    if not os.path.exists(config.vocab_filename):    # if vocab doesn't exist, then build a new one
        build_vocab(vocabdata_filename, config.vocab_filename, config.vocab_size)   # 调用build_vocab函数，输入vocabdata_filename

    # read categories and vocab
    categories, cat_to_id = read_category()
    words, word_to_id = read_vocab(config.vocab_filename)
    config.vocab_size = len(words)  # 更新配置参数中的词汇表大小

    # trans vector file to numpy file
    if not os.path.exists(config.vector_word_npz):   # if word vector file doesn't exist, then build
        export_word2vec_vectors(word_to_id, config.vector_word_filename, config.vector_word_npz)    # 调用loader.py的函数export_word2ve_vectors以将训练好的词向量保存为numpy数组
    config.pre_trianing = get_training_word2vec_vectors(config.vector_word_npz)     # 加载预训练词向量

    model = TextCNN(config)
    train()     # 进行训练

