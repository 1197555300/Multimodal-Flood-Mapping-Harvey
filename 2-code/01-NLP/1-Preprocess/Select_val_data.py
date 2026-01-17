import random
import csv
import os
import emoji
import re


def remove_emoji(str):#定义函数用以去除emoji表情
    return ''.join(c for c in str if c not in emoji.UNICODE_EMOJI)



def remove_characters(str):
    string = re.sub(r"&amp;", "", str)
    # sub(pattern, repl, string, count=0, flags=0)
    # pattern：表示正则中的模式字符串；
    # repl：表示要替换的字符串（即匹配到pattern后替换为repl），也可以是个函数；
    # string：表示要被处理（查找替换）的原始字符串；
    # count：可选参数，表示要替换的最大次数，而且必须是非负整数，该参数默认为0，即所有的匹配都会替换；
    # flags：可选参数，表示编译时用的匹配模式（如忽略大小写、多行模式等），数字形式，默认为0。
#将str中的&amp去除，
    # 去emoji
    new_str = remove_emoji(string)#调用函数
    # 去link
    results = re.compile(r'https://[a-zA-Z0-9.?/&=:]*', re.S)
    #re.compile(pattern, flags=0)
    # 起到的是一个预编译的效果，在进行匹配前，先把匹配规则进行预先编译，生成正则对象
    # pattern:指定编译时的表达式字符串
    # flags:编译标志位，用来修改正则表达式的匹配方式。支持 re.L|re.M 同时匹配
    # flags标志位参数
    # re.I(re.IGNORECASE) ：使匹配对大小写不敏感
    # re.L(re.LOCAL) ：做本地化识别（locale - aware）匹配
    # re.M(re.MULTILINE) ：多行匹配，影响 ^ 和 $
    # re.S(re.DOTALL) ：使.匹配包括换行在内的所有字符
    # re.U(re.UNICODE)：根据Unicode字符集解析字符。这个标志影响 \w, \W, \b, \B.
    # re.X(re.VERBOSE)：该标志通过给予你更灵活的格式以便你将正则表达式写得更易于理解。
#ie:
    # import re
    # pattern = re.compile('[a-zA-Z]')
    # result = pattern.findall('as3SiOP')
    # print(result)
    #匹配https://开头，以a-z,A-Z.?/&=:任意符号结尾的
    new_str = results.sub("", new_str)
    # sub(replacement, string[, count=0])
    # replacement是被替换成的文本
    # string是需要被替换的文本
    # count是一个可选参数，指最大被替换的数量
# ie.
    # p=re.compile('(blue|white|red)')
    # pring(p.sub('color','blue socks and red shoes'))
    # 输出：(color socks and color shoes)
    # 这里是将https://开头的都去掉
    results = re.compile(r'https://[a-zA-Z0-9.?/&=:]*', re.S)
    new_str = results.sub("", new_str)
    # 去link
    results = re.compile(r'http://[a-zA-Z0-9.?/&=:]*', re.S)
    new_str = results.sub("", new_str)
    results = re.compile(r'http://[a-zA-Z0-9.?/&=:]*', re.S)
    new_str = results.sub("", new_str)
    # 去at
    results = re.compile(r'@[a-zA-Z0-9.?/&=:]*', re.S)
    new_str = results.sub("", new_str)
    # 去特殊字符（非数字、字母、！？'\`的都替换为空格）
    new_str = re.sub(r"[^A-Za-z0-9(),!?'\`]", " ", new_str)
    # 合并多余空格
    new_str = ' '.join(new_str.split())
    #split()对字符串进行分割成多个字符串数组，默认以空格、换行、制表符为分隔符
    # ' '.join用空格对字符进行连接生成一个新的字符串
    return new_str


def remove_regular_characters(text):#移除正则字符
    new_str = re.sub('\W+', ' ', text)
    # 匹配text中的一个或多个非字母，并将其替换为空格
    return new_str


def clean_str(string):
    string = re.sub(r"[^A-Za-z0-9(),!?\'\`]", " ", string)#将非字母、数字、?!\'`的符号替换为空格，^表非
    string = re.sub(r"\'s", "", string)#将's删掉
    string = re.sub(r"\'ve", " have", string)#将've改为 have
    string = re.sub(r"n\'t", " not", string)#将n't改为 not
    string = re.sub(r"\'re", "", string)#将're删掉
    string = re.sub(r"\'d", "", string)#将'd删掉
    string = re.sub(r"\'ll", " will", string)#将'll改为will
    string = re.sub(r",", " ", string)#将,改为空格符
    string = re.sub(r"!", " ", string)#将！改为空格符
    string = re.sub(r"\(", " ", string)#将\( 改为空格符
    string = re.sub(r"\)", " ", string)#将\)改为空格符
    string = re.sub(r"\?", " ", string)#将\?改为空格符
    string = re.sub(r"!", " ", string)#将!改为空格符（上面也有这一句）
    results = re.compile(r"'[a-zA-Z0-9.?/&=:]*", re.S)  # remove "'s, 'm, ect."
    string = results.sub("", string)
    #x=re.compile()定义匹配规则，x.sub('',y)，将符合匹配规则的删除，其中y是要修改的文本，
    string = re.sub(r"\s{2,}", " ", string)#将连续两个以上的空格符改为一个空格符
    #\s匹配空格符
    # {N} - 匹配N次
    # {M, N} - 匹配M到N次
    # {, N} - 匹配最多N次
    # {M, } - 匹配至少M次
    return string


# def remove_stopwords(str):#去停用词，这里师姐觉得推特短文本多，故自己建了个停用词库，是上面remove_characters函数
#     # stopwords = nltk.download('stopwords')
#     stop_words = set(stopwords.words('english'))#将停用词赋予变量stop_word
#     word_tokens = word_tokenize(str)#如果输入参数为文本，则对文本按句子进行分割，如果输入参数为句子，则对句子进行分词
#     filtered_str = [w for w in word_tokens if not w in stop_words]
#     filtered_str = []
#     for w in word_tokens:
#         if w not in stop_words:
#             filtered_str.append(w)
#     return filtered_str


def list_to_str(list):   # list to string
    str = ' '
    return (str.join(list))#将传入的列表list转为str


def clean_doc(line):    # remove words shorted than 1 character
    string = line.split()#以空格为分隔符将词分开
    string = [w for w in string if len(w) > 1]#去掉程度小于等于1的词
    new_string = list_to_str(string)#调用list_to_str函数，传入的列表string转为str
    # new_string = ''.join([i for i in new_string if not i.isdigit()])
    #isdigit()判断是否是数字，如果i不是数字则保留，是数字则去除
    #如果提及了死亡人数呢？
    new_string = re.sub(r"\s{2,}", " ", new_string)#匹配至少连续两个空格符替换成一个空格符
    # print(new_string)
    new_string = re.sub(r"rt ", "", new_string)#推特里rt字样是转发，是否可以直接把转发的推文直接去掉而不是把rt两个字母去掉呢？
    return new_string


def select_sample(n_samples, file):
    n_samples += 1#n_samples=n_samples+1
    samples = []#定义空列表
    line_counter = 0#用以计算有多少行
    with open(file, 'r') as csvfile:
        reader = csv.reader(csvfile)#此时reader返回的值是csvfile文件中每行的列表，将每行读取的值作为列表返回。
        # 通过‘,’分割csv格式的数据，并将分割好的每行数据存入列表中，并且还去除了每行最后分割产生的数据尾部的空格、换行符、制表符等等
        for line in reader:#对reader列表逐个对象进行读取
            if line_counter < n_samples + 1:#如果line_counter 小于 n_samples + 1
                samples.append(line)#则将line输入到samples这一列表里
            elif random.random() < (n_samples + 1) * 1. / (line_counter + 1):#如果line_counter大于等于n_samples+1，且(0,1)之间的随机浮点数小于(n_samples + 1)/ (line_counter + 1)
                #     random.random()随机生成(0,1)之间的浮点数
                samples[random.randint(0, (n_samples - 1))] = line#将line替换掉samples[random.randint(0, (n_samples - 1))]，这不就随机替换了吗

            line_counter += 1#line_counter=line_counter+1
    return samples

    #
    # val_end = False
    # con = 0
    # while val_end == False:
    #     if con != n_samples:
    #         with open('Text_val_random2000.csv', 'a') as randomfile:
    #             writer_m = csv.writer(randomfile)
    #             writer_m.writerow(samples[con])
    #             con += 1
    #             print(con, 'tweets down')
    #         randomfile.close()
    #     elif con == n_samples:
    #         val_end = True

# 师姐原本的

# if __name__ == "__main__":
#     # id -> to get full text
#     with open(r'D:\huangheng\NLP\paper1\1-HOUSTON FLOODING\3-HOUSTON TWITS\Houston_Flood_text_Merge.csv','r',encoding="utf-8") as originalfile:
#     #with open('Houston2019_text_Merge.csv', 'r') as originalfile:#读取原始推文数据
#         lines = csv.reader(originalfile)#通过‘,’分割csv格式的数据，并将分割好的每行数据存入列表中，并且还去除了每行最后分割产生的数据尾部的空格、换行符、制表符等等
#         for line in lines:
#             originalid = str(line[1])#将Houston2019_text_Merge.csv文件里的第二列（上面是id）转为str类型
#             with open(r'D:\huangheng\NLP\paper1\1-HOUSTON FLOODING\3-HOUSTON TWITS\副本Text_val_random500_4tags.csv','r') as tagfile:
#             #with open('Text_val_random500_4tags.csv', 'r') as tagfile:#打开标签数据
#                 rows = csv.reader(tagfile)
#                 for row in rows:
#                     tagid = str(row[1])#将Text_val_random500_4tags.csv文件里的第二列（也是id）转为str类型
#                     if originalid == tagid:#如果原始推文和标签推文用户id一致
#                         text = line[2]#则将Houston2019_text_Merge.csv（原始推文数据）文件里的第三列赋值给text
#                         #预处理推文文本
#                         new_str = remove_characters(text)#正则化text
#                         new_str = (clean_str(new_str)).lower()#去掉一些脏东西如()，把'll改为will等
#                         new_text = clean_doc(new_str)#去掉词长度小于1的
#                         #
#                         #tag = str(row[4])#应该是想将Text_val_random500_4tags.csv文件里的类别标签列赋值给tag，但是在类别标签在第四列，应该为
#                         tag=str(row[3])
#                         newline = [originalid, new_text, tag]#定义新列表，分别为用户id，推特文本，类别标签，且推特文本经过处理
#                         # save file
#
#                         with open('random500_4tags_clean.csv', 'a') as savefile:#参数a：打开一个文件用于追加。如果该文件已存在，文件指针将会放在文件的结尾。也就是说，新的内容将会被写入到已有内容之后。如果该文件不存在，创建新文件进行写入。
#                             #创建一个random500_4tags_clean.csv文件，四类标签的文本均在
#                             writer = csv.writer(savefile)#用于读写序列化的数据
#                             writer.writerow(newline)#将newline列表写入文件random500_4tags_clean.csv中
#                         savefile.close()
#
#                         # 4 classes -> 4 documents
#                         save_4file = 'random500_4tags_clean_class.' + tag + '.csv'#输出：random500_4tags_clean_class.tag(定义的类别标签名称).csv
#                         with open(save_4file, 'a') as csvf:#每个文件包括四类标签其中的一类
#                             writer = csv.writer(csvf)
#                             writer.writerow(newline)
#                         csvf.close()
#             tagfile.close()
#     originalfile.close()
#
#     # sorting train, test, validation data
#     #训练，测试，验证
#     class1 = [225, 45, 45]
#     class2 = [15, 3, 3]
#     class3 = [2181, 436, 437]
#     class4 = [167, 33, 35]
#
#     rootdir = os.getcwd()    # 用于返回当前工作目录
#     list = os.listdir(rootdir)# 用于返回指定的文件夹包含的文件或文件夹的名字的列表
#     for i in range(0, len(list)):
#         try:
#             data_name = list[i].split('.')[0]
#             print(data_name)
#             if data_name == 'random500_4tags_clean_class':
#                 file_num = list[i].split('.')[1]
#                 if file_num == '1': class_num = class1
#                 if file_num == '2': class_num = class2
#                 if file_num == '3': class_num = class3
#                 if file_num == '4': class_num = class4
#                 file_path = os.path.join(rootdir, list[i])#用于路径拼接文件路径，可以传入多个路径
#                 for j in range(0, 3):
#                     random_tweets = select_sample(int(class_num[j]), file_path)
#                     if j == 0: save_path = 'Houston.train.csv'
#                     if j == 1: save_path = 'Houston.test.csv'
#                     if j == 2: save_path = 'Houston.val.csv'
#                     with open(save_path, 'a') as houston:
#                         writer = csv.writer(houston)
#                         for tweet in random_tweets:
#                             text = tweet[1]
#                             cato = tweet[2]
#                             newline = [text, cato]
#                             writer.writerow(newline)
#                     houston.close()
#             else:
#                 continue
#         except:
#             continue


# 我改了之后的
if __name__ == "__main__":
    #
    with open(r'C:\Users\Admin\Desktop\洪水识别\1-data\01-Tweets\1-ori\Houston_Flood_text_Merge.csv', 'r', encoding='ISO-8859-1') as tagfile:
            # with open('Text_val_random500_4tags.csv', 'r') as tagfile:#打开标签数据。encoding='ISO-8859-1'
            # 总共有3625行
        rows = csv.reader(tagfile)      # 逐行读取，然后存在一个列表里
        for row in rows:
            tagid = str(row[1][2:])     # 将Text_val_random500_4tags.csv文件里的第二列（也是id）转为str类型

            text = str(row[3])   # 则将Houston2019_text_Merge.csv（原始推文数据）文件里的第三列赋值给text
                            # 预处理推文文本
            # geotype = str(row[6])
            lat = str(row[7])   # 保存经度
            lon = str(row[8])   # 保存维度

            new_str = remove_characters(text)   # 正则化text
            new_str = (clean_str(new_str)).lower()  # 去掉一些脏东西如()，把'll改为will等
            new_text = clean_doc(new_str)   # 去掉词长度小于1的
            # tag = str(row[3])     # 赋标签
            # newline = [tagid, new_text, geotype, lat, lon]    # 定义新列表，分别为用户id，推特文本，类别标签，且推特文本经过处理
            newline = [tagid, new_text, lat, lon]    # 定义新列表，分别为用户id，推特文本，类别标签，且推特文本经过处理
                        # save file
            with open(r'C:\Users\Admin\Desktop\clean_ori.csv', 'a', encoding='utf-8',newline='') as savefile:#参数a：打开一个文件用于追加。如果该文件已存在，文件指针将会放在文件的结尾。也就是说，新的内容将会被写入到已有内容之后。如果该文件不存在，创建新文件进行写入。
                            # 创建一个csv文件，存储id+标签+文本
                writer = csv.writer(savefile)   # 用于读写序列化的数据
                writer.writerow(newline)    # 将newline列表写入文件random500_4tags_clean.csv中
            # savefile.close()

                        # 4 classes -> 4 documents
            # save_2file = 'random500_2tags_clean_class.' + tag + '.csv'#输出：random500_4tags_clean_class.tag(定义的类别标签名称).csv
            # with open(save_2file, 'a') as csvf:#每个文件包括四类标签其中的一类
            #     writer = csv.writer(csvf)
            #     writer.writerow(newline)
            # csvf.close()
tagfile.close()
print('预处理结束')


# sorting train, test, validation data
#训练，测试，验证
# class1 = [225, 45, 45]
# class2 = [15, 3, 3]
# class3 = [2181, 436, 437]
# class4 = [167, 33, 35]
#
# # # 获取训练、测试、验证集
# # rootdir = os.getcwd()    # 用于返回当前工作目录
# # list = os.listdir(rootdir)# 用于返回指定的文件夹包含的文件或文件夹的名字的列表
# # for i in range(0, len(list)):
# #     try:
# #         data_name = list[i].split('.')[0]
# #         print(data_name)
# #         # if data_name == 'random500_4tags_clean_class':
# #         if data_name=='random500_4tags_clean':
# #             file_num = list[i].split('.')[1]
# #             if file_num == '1': class_num = class1
# #             if file_num == '2': class_num = class2
# #             if file_num == '3': class_num = class3
# #             if file_num == '4': class_num = class4
# #             file_path = os.path.join(rootdir, list[i])#用于路径拼接文件路径，可以传入多个路径
# #             for j in range(0, 3):
# #                 random_tweets = select_sample(int(class_num[j]), file_path)
# #                 if j == 0: save_path = 'Houston.train.csv'
# #                 if j == 1: save_path = 'Houston.test.csv'
# #                 if j == 2: save_path = 'Houston.val.csv'
# #                 with open(save_path, 'a') as houston:
# #                     writer = csv.writer(houston)
# #                     for tweet in random_tweets:
# #                         text = tweet[1]
# #                         cato = tweet[2]
# #                         newline = [text, cato]
# #                         writer.writerow(newline)
# #                 houston.close()
# #         else:
# #             continue
# #     except:
# #         continue
#
#
# # 获取训练、测试、验证集
# rootdir = os.getcwd()    # 用于返回当前工作目录
# list = os.listdir(rootdir)# 用于返回指定的文件夹包含的文件或文件夹的名字的列表
# for i in range(0, len(list)):
#     try:
#         data_name = list[i].split('.')[0]
#         print(data_name)
#         # if data_name == 'random500_4tags_clean_class':
#         if data_name=='random500_2tags_clean':
#             file_num = list[i].split('.')[1]
#             if file_num == '0': class_num = class1
#             if file_num == '1': class_num = class2
#             file_path = os.path.join(rootdir, list[i])#用于路径拼接文件路径，可以传入多个路径
#             for j in range(0, 3):
#                 random_tweets = select_sample(int(class_num[j]), file_path)
#                 if j == 0: save_path = 'Houston.train.csv'
#                 if j == 1: save_path = 'Houston.test.csv'
#                 if j == 2: save_path = 'Houston.val.csv'
#                 with open(save_path, 'a') as houston:
#                     writer = csv.writer(houston)
#                     for tweet in random_tweets:
#                         text = tweet[1]
#                         cato = tweet[2]
#                         newline = [text, cato]
#                         writer.writerow(newline)
#                 houston.close()
#         else:
#             continue
#     except:
#         continue