# 调用训练好的CNN模型对文本进行分类
import numpy as np
from keras.models import load_model
from keras.preprocessing.text import Tokenizer
import fasttext

# 加载TextCNN模型h5文件
TextCNN = load_model(r'D:\huangheng\NLP\paper1\3-output\test_model_4_1.h5')
# 加载fasttext模型
model_cbow = fasttext.load_model(r'D:\huangheng\NLP\paper1\2-code\fasttext.bin')
# 获取需要进行分类的推文数据
file =r'D:\huangheng\NLP\paper1\2-code\model_from_shijie\data\Houston.test.csv'


texts=[]    # 用以存放推文句子
vectors=[]		#用以存放词向量
def randomize_word_vector():
	# 生成600维向量
	vec=np.random.rand(600)
	# 将向量范围缩放到(0,1)
	vec=vec/np.linalg.norm(vec)
	return vec

with open(file, "r",encoding='utf-8') as f:
	tweets=f.readlines()
	chunk_size=len(tweets)//14
	for i in range(14):		# 分四块读取
		print('正在准备读取第%s份文件' % i)
		start_index=i*chunk_size
		end_index=start_index+chunk_size
		chunk=tweets[start_index:end_index]
		for tweet in chunk:
			texts.append(tweet)		# 存放推文
			for word in tweet:
				# 获取单词向量
				if word in model_cbow:
					vector=model_cbow.get_word_vector(word)
				else:
					vector=randomize_word_vector()	# 如果不在词表中则随机向量化。更好的方式是将这些不在词表中的词统一替换为一个特殊的标记如<UNK>,然后在训练FastText模型时将这个标记作为一个特殊的词进行处理
				vectors.append(vector)

# 填充使具有相同的长度
print("padding...")
max_len = 150
padded_sequence = pad_sequence(vectors,max_len)

# 预测类别
print("正在预测类别")
predictions = model.predict(padded_sequence)
predicted_class = np.argmax(predictions,axis=-1)

# 保存预测结果
print("正在保存预测结果")
output_file = open(predict_savefile, 'a')
for item in predicted_class:
	newline=str(item)
	output_file.writelines(newline)
	output_file.writelines('\n')
output_file.close()