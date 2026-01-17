from __future__ import print_function

import os
import sys
import re
import numpy as np
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
from keras.utils import to_categorical
import fasttext
from sklearn.model_selection import train_test_split
# from gensim.model import FastText
fasttext.FastText.eprint=lambda x:None


dim=600
#将所有数据类型都利用pickle.dumps()方法进行序列化，

class TextProcessing:
	"""
	Processing util for working with text data.
	"""
	def __init__(self, texts, labels, EMBEDDING_DIM=600, MAX_SEQUENCE_LENGTH=100, MAX_NB_WORDS=20000, VALIDATION_SPLIT=0.0):
		"""
		Instantiates the class.

		Parameters
		----------
		texts: A list (numpy array) containing texts of the docs to be classified.
		labels: A list containing labels for the docs to be classified.
		EMBEDDING_DIM: Dimension of the word embedding. Default is 300.
		MAX_SEQUENCE_LENGTH: Maximum length of the document. Default is 100.
		MAX_NB_WORDS: Maximum number of words-tokens to be considered. Default is 20000.
		VALIDATION_SPLIT: The fraction of the data to be used as validation.
		"""
		self.texts = texts
		self.EMBEDDING_DIM = EMBEDDING_DIM
		self.MAX_NB_WORDS = MAX_NB_WORDS
		self.MAX_SEQUENCE_LENGTH = MAX_SEQUENCE_LENGTH
		self.labels_index = dict((x,i) for i,x in enumerate(set(labels)))
		self.labels = [self.labels_index[x] for x in labels]
		self.VALIDATION_SPLIT = VALIDATION_SPLIT


	def preprocess(self):
		"""
		Preprocess the textual data.

		Returns
		-------
		x_train: The processed-sequenced training data.
		y_train: Processed training labels
		x_val: The processed-sequenced validation data
		y_val: processed validation labels
		x_test
		y_test
		word_index: A dictionary containing the word-tokens and their indices for the sequencing.
		"""
		tokenizer = Tokenizer(num_words=self.MAX_NB_WORDS)#最后返回的是最常见的、出现频率最高的num_words个字词，这里MAX_NB_WORDS=10000，默认是none处理所有字词
		# tokenizer=pickle.dumps(tokenizer)
		tokenizer.fit_on_texts(self.texts)#应用在text上，指将类不返回值
		sequences = tokenizer.texts_to_sequences(self.texts)#转为序列的列表，列表中每个序列对应于一段输入文本

		word_index = tokenizer.word_index#将单词（字符串）映射为它们的排名或者索引
		print('Found %s unique tokens.' % len(word_index))

		data = pad_sequences(sequences, maxlen=self.MAX_SEQUENCE_LENGTH)
		# data=pickle.dumps(data)
		labels = to_categorical(np.asarray(self.labels))
		# labels=pickle.dumps(labels)

		print('Shape of data tensor:', data.shape)
		print('Shape of label tensor:', labels.shape)

		# split the data into a training set and a validation set
		if (self.VALIDATION_SPLIT):
			indices = np.arange(data.shape[0])
			np.random.shuffle(indices)

			data = data[indices]
			labels = labels[indices]
			num_validation_samples = int(self.VALIDATION_SPLIT * data.shape[0])

			# x_train = data[:-num_validation_samples]
			# y_train = labels[:-num_validation_samples]
			# x_val = data[-num_validation_samples:]
			# y_val = labels[-num_validation_samples:]

			x_train,x_val=train_test_split(data,train_size=0.2,random_state=48)
			y_train,y_val=train_test_split(labels,train_size=0.2,random_state=48)
			x_test,x_val=train_test_split(x_val,test_size=0.5,random_state=42)
			y_test,y_val=train_test_split(y_val,test_size=0.5,random_state=42)
		else:
			x_train = data
			y_train = labels
			x_val = None
			y_val = None
			x_test = None
			y_test = None

		return x_train, y_train, x_val, y_val,x_test,y_test,word_index





	# def build_embedding_index_from_word2vec(self, fname, vocab):
	# 	"""
	# 	Build an index of the word embeddings using google word2vec.
	#
	# 	Parameters
	# 	----------
	# 	fname: Path to the file containing Google word2vecs.
	# 	vocab: A dict containing words with indices.
	#
	# 	Returns
	# 	-------
	# 	A dict containing words in the vocab and their word vecs.
	# 	"""
	# 	print('Indexing word vectors.')
	#
	# 	embeddings_index = {}
	# 	with open(fname, "rb") as f:
	# 		header = f.readline()
	# 		vocab_size, layer1_size = map(int, header.split())
	# 		binary_len = np.dtype('float32').itemsize * layer1_size
	#
	# 		print(vocab_size, layer1_size, binary_len)
	#
	# 		for line in range(vocab_size):
	# 		    word = []
	# 		    while True:
	# 		        ch = f.read(1)
	# 		        if ch == ' ':
	# 		            word = ''.join(word)
	# 		            break
	# 		        if ch != '\n':
	# 		            word.append(ch)
	# 		    if word in vocab:
	# 		        embeddings_index[word] = np.fromstring(f.read(binary_len), dtype='float32')
	# 		    else:
	# 		        f.read(binary_len)
	# 	return embeddings_index
	#
	#
	#
	#
	# def build_embedding_index_from_glove(self, fname, vocab):
	# 	"""
	# 	Build an index of the word embeddings using Glove word2vec.
	#
	# 	Parameters
	# 	----------
	# 	fname: Path to the file containing Glove word2vecs.
	# 	vocab: A dict containing words with indices.
	#
	# 	Returns
	# 	-------
	# 	A dict containing words in the vocab and their word vecs.
	# 	"""
	# 	print('Indexing word vectors.')
	# 	embeddings_index = {}
	# 	for line in open(fname):
	# 		record = line.split()
	# 		word = record[0]
	# 		coefs = np.asarray(values[1:], dtype='float32')
	# 		embeddings_index[word] = coefs
	# 	return embeddings_index





	def build_embedding_index_from_fasttex(self):
		"""
		Build an index of the word embeddings using facebook fasttext.

		Parameters
		----------
		fname: Path to the file containing fasttext word2vecs.
		vocab: A dict containing words with indices.

		Returns
		-------
		A dict containing words in the vocab and their word vecs.
		"""
		model_cbow = fasttext.load_model(r'D:\huangheng\NLP\paper1\2-code\fasttext.bin')
		print('Indexing word vectors.')
		embeddings_index = {}
		file = r'D:\huangheng\NLP\paper1\2-code\4tags_clean_file.txt'
		with open(file, "r", encoding='utf-8') as f:
			tweets = f.readlines()
			for tweet in tweets:
				words=tweet.split()
				for word in words:
					if word in model_cbow:
						embeddings_index[word]=model_cbow.get_word_vector(word)
					else:
						embeddings_index[word]=randomize_word_vector()#如果不在fasttext模型中则随机生成
						return embeddings_index
			# 分词并获取每个词的CBOW向量

def randomize_word_vector():
	# 生成600维向量
	vec=np.random.rand(dim)
	# 将向量范围缩放到(0,1)
	vec=vec/np.linalg.norm(vec)
	return vec


