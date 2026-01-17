# import chardet
# data=open(r'rt-polarity.neg','rb').read()
# print(chardet.detect(data))
import sys
import os
import json

import keras.callbacks
from text_processing_util import TextProcessing
from text_cnn import kimCNN
#import cPickle
import  pickle as cPickle
import pylab as pl
import matplotlib.pyplot as plt


MAX_SEQUENCE_LENGTH = 150
MAX_NB_WORDS = 300000
EMBEDDING_DIM = 600
VALIDATION_SPLIT = 0.2




# pos_file = 'rt-polarity.pos'
# neg_file = 'rt-polarity.neg'
# fname = sys.argv[1]#fname=path to word2vec file

# file=r'D:\huangheng\NLP\paper1\2-code\4tags_clean_file.txt'
# label_file=r'D:\huangheng\NLP\paper1\2-code\4tags_clean_label.txt'

file=r'D:\huangheng\NLP\paper1\3-output\2tags_text.txt'
label_file=r'D:\huangheng\NLP\paper1\3-output\2tags_label.txt'

# Prepare text samples and their labels
print('Processing text dataset')

texts=[]
labels=[]
# encoding='Windows-1252'
# 获取推文列表
with open(file, "r",encoding='utf-8') as f:
	tweets=f.readlines()
	for tweet in tweets:
		texts.append(tweet)

#获取标签列表
with open(label_file, "r",encoding='utf-8') as f:
	label=f.readlines()
	for l in label:
		labels.append(l)
	# for line in f:
	#     labels.append('neg')
	#     texts.append(line.strip())


print("Found %s texts" %len(texts))
print("Found %s labels" %len(labels))

tra_loss=[]
val_loss=[]


tp = TextProcessing(texts, labels, EMBEDDING_DIM, MAX_SEQUENCE_LENGTH, MAX_NB_WORDS, VALIDATION_SPLIT)#preprocess the text data
# pickle.dump(tp)
x_train, y_train, x_val, y_val,x_test,y_test,word_index = tp.preprocess()#split into train and test data
# x_train,y_train,x_val,y_val,word_index=pickle.dumps(x_train,y_train,x_val,y_val,word_index)
embeddings_index =tp.build_embedding_index_from_fasttex()
print('Found %s word vectors.' % len(embeddings_index))
#处理后序列号数据
cPickle.dump([word_index, embeddings_index], open('tokenization_and_embedding.p', 'wb'))
#处理后序列化数据

labels_index = tp.labels_index#获取标签索引
# 构建CNN模型
model = kimCNN(EMBEDDING_DIM, MAX_SEQUENCE_LENGTH, MAX_NB_WORDS, embeddings_index, word_index, labels_index=labels_index)
print(model.summary())
# 定义早停
callback=keras.callbacks.EarlyStopping(monitor='val_acc',patience=10,mode='max',restore_best_weights=True)
# 拟合模型
history=model.fit(x=x_train, y=y_train, batch_size=64, epochs=50, validation_data=(x_val, y_val),callbacks = [callback])
model.evaluate(x_test, y_test, batch_size=64)
model.save(r'D:\huangheng\NLP\paper1\3-output\test_model_2_4.h5')

# 出图
epochs=range(len(history.history['acc']))
plt.figure()
plt.plot(epochs,history.history['acc'],'b',label='Training acc')
plt.plot(epochs,history.history['val_acc'],'r',label='Validation acc')
plt.title('Training and Validation accuracy')
plt.legend()
plt.savefig(r'D:\huangheng\NLP\paper1\3-output\test_model_2_4_acc.jpg')

plt.figure()
plt.plot(epochs,history.history['loss'],'b',label='Training loss')
plt.plot(epochs,history.history['val_loss'],'r',label='Validation val_loss')
plt.title('Training and Validation loss')
plt.legend()
plt.savefig(r'D:\huangheng\NLP\paper1\3-output\test_model_2_4_loss.jpg')







