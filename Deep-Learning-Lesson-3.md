# Program 1

# In the code provided there are three mistakes which stops the code to get run successfully; find those mistakes and explain why they need to be corrected to be able to get the code run.

# Program Description:

1. The first step is to import all the necessary libraries to import and read the dataset. The source code has been provided which is an imdb dataset. 
2. The dataset consists of reviews and the sentiment which is either positive or negative.
3. The three mistakes in the codes which need to be rectified so that the program can get executed.
4. The first part is to enter the input dimension which is the vocabulary size of the dataset i.e.  10000 here.
5. The second correction is to enter the number of neurons in the outer layer correctly which is 3.
6. The activation function needs to be corrected in the output layer it is sigmoid and is replaced by softmax. After making the above changes the code is executed and the resulting accuracy achieved is 93.15 %

# Program / Source Code

from keras.models import Sequential
from keras import layers
from keras.preprocessing.text import Tokenizer
import pandas as pd
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
import re
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from keras.preprocessing.sequence import pad_sequences
from keras import initializers, regularizers, constraints, optimizers, layers
df = pd.read_csv('C:/Users/Devna Chaturvedi/Desktop/Summer Semester - Python/DeepLearning_Lesson3/DeepLearning_Lesson3/imdb_master.csv',encoding='latin-1')
print(df.head())
sentences = df['review'].values
y = df['label'].values

df = df.drop(['Unnamed: 0','type','file'],axis=1)
df.columns = ["review","sentiment"]
print(df.head())
df = df[df.sentiment != 'unsup']
df['sentiment'] = df['sentiment'].map({'pos': 1, 'neg': 0})
print(df.head())
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()



-tokenizing data
tokenizer = Tokenizer(num_words=2000)
tokenizer.fit_on_texts(sentences)
-getting the vocabulary of data
sentences = tokenizer.texts_to_matrix(sentences)
def clean_text(text):
    text = re.sub(r'[^\w\s]','',text, re.UNICODE)
    text = text.lower()
    text = [lemmatizer.lemmatize(token) for token in text.split(" ")]
    text = [lemmatizer.lemmatize(token, "v") for token in text]
    text = [word for word in text if not word in stop_words]
    text = " ".join(text)
    return text

df['Processed_Reviews'] = df.review.apply(lambda x: clean_text(x))
le = preprocessing.LabelEncoder()
y = le.fit_transform(y)
X_train, X_test, y_train, y_test = train_test_split(sentences, y, test_size=0.25, random_state=1000)

tokenizer = Tokenizer(num_words= 2000)
tokenizer.fit_on_texts(df['Processed_Reviews'])
list_tokenized_train = tokenizer.texts_to_sequences(df['Processed_Reviews'])

model = Sequential()

model.add(layers.Dense(300, input_dim= 2000, activation='relu'))
model.add(layers.Dense(3, activation='softmax'))
model.compile(loss='sparse_categorical_crossentropy',optimizer='adam',metrics=['acc'])
history = model.fit(X_train,y_train, epochs=5, verbose=True, validation_data=(X_test,y_test), batch_size=256)

# Output:

- acc: 0.9232
61184/75000 [=======================>......] - ETA: 0s - loss: 0.2959 - acc: 0.9227
62208/75000 [=======================>......] - ETA: 0s - loss: 0.2960 - acc: 0.9226
63232/75000 [========================>.....] - ETA: 0s - loss: 0.2963 - acc: 0.9222
64256/75000 [========================>.....] - ETA: 0s - loss: 0.2965 - acc: 0.9219
65280/75000 [=========================>....] - ETA: 0s - loss: 0.2968 - acc: 0.9216
66304/75000 [=========================>....] - ETA: 0s - loss: 0.2970 - acc: 0.9215
67328/75000 [=========================>....] - ETA: 0s - loss: 0.2970 - acc: 0.9214
68352/75000 [==========================>...] - ETA: 0s - loss: 0.2971 - acc: 0.9213
69376/75000 [==========================>...] - ETA: 0s - loss: 0.2969 - acc: 0.9214
70400/75000 [===========================>..] - ETA: 0s - loss: 0.2972 - acc: 0.9211
71424/75000 [===========================>..] - ETA: 0s - loss: 0.2973 - acc: 0.9210
72448/75000 [===========================>..] - ETA: 0s - loss: 0.2975 - acc: 0.9207
73472/75000 [============================>.] - ETA: 0s - loss: 0.2977 - acc: 0.9207
74496/75000 [============================>.] - ETA: 0s - loss: 0.2980 - acc: 0.9204
75000/75000 [==============================] - 5s 63us/step - loss: 0.2981 - acc: 0.9203 - val_loss: 1.0650 - val_acc: 0.5038


# Program 2 

# Add embedding layer to the model, did you experience any improvement?

# Program Description:

1. The first step is to import all the necessary libraries to import and read the dataset. The source code has been provided which is an imdb dataset. 
2. The dataset consists of reviews and the sentiment which is either positive or negative.
3. The activation function is softmax and the accuracy achieved is 93.15 % without introducing embedded layers.
4. The given source code has to be tweaked by inserting embedding layers to improve the accuracy of the overall program.
5. To introduce the embedding we need to import libraries to flatten and connect the dense layers with each other like embedding, layers, dropout, flatten.
6. The maxlen is provided which is 130 followed by pad sequences. The embedding syntax requires input for max features and embed size which is 130 and 128 respectively. 
7. The  dropout number used is 0.05.
8. Training is carried on 40000 samples and validation on 10000 samples.
9. The resulting accuracy is 95.29% 

# Program / Source Code:

from keras.models import Sequential
from keras import layers
from keras.preprocessing.text import Tokenizer
import pandas as pd
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
import re
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from keras.preprocessing.sequence import pad_sequences
from keras.layers import Dense , Input , LSTM , Embedding, Dropout , Activation, GRU, Flatten
from keras.layers import Bidirectional, GlobalMaxPool1D
from keras.models import Model, Sequential
from keras.layers import Convolution1D
from keras import initializers, regularizers, constraints, optimizers, layers
df = pd.read_csv('C:/Users/Devna Chaturvedi/Desktop/Summer Semester - Python/DeepLearning_Lesson3/DeepLearning_Lesson3/imdb_master.csv',encoding='latin-1')
print(df.head())
sentences = df['review'].values
y = df['label'].values

df = df.drop(['Unnamed: 0','type','file'],axis=1)
df.columns = ["review","sentiment"]
print(df.head())
df = df[df.sentiment != 'unsup']
df['sentiment'] = df['sentiment'].map({'pos': 1, 'neg': 0})
print(df.head())
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = re.sub(r'[^\w\s]','',text, re.UNICODE)
    text = text.lower()
    text = [lemmatizer.lemmatize(token) for token in text.split(" ")]
    text = [lemmatizer.lemmatize(token, "v") for token in text]
    text = [word for word in text if not word in stop_words]
    text = " ".join(text)
    return text

df['Processed_Reviews'] = df.review.apply(lambda x: clean_text(x))
-tokenizing data
tokenizer = Tokenizer(num_words=2000)
tokenizer.fit_on_texts(sentences)
-getting the vocabulary of data
sentences = tokenizer.texts_to_matrix(sentences)

le = preprocessing.LabelEncoder()
y = le.fit_transform(y)
X_train, X_test, y_train, y_test = train_test_split(sentences, y, test_size=0.25, random_state=1000)
max_features = 6000
tokenizer = Tokenizer(num_words=max_features)
tokenizer.fit_on_texts(df['Processed_Reviews'])
list_tokenized_train = tokenizer.texts_to_sequences(df['Processed_Reviews'])

maxlen = 130
X_t = pad_sequences(list_tokenized_train, maxlen=maxlen)
y = df['sentiment']

embed_size = 128
model = Sequential()
model.add(Embedding(max_features, embed_size))
model.add(Bidirectional(LSTM(32, return_sequences = True)))
model.add(GlobalMaxPool1D())
model.add(Dense(20, activation="relu"))
model.add(Dropout(0.05))
model.add(Dense(1, activation="sigmoid"))
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

batch_size = 256
epochs = 5
model.fit(X_t,y, batch_size=batch_size, epochs=epochs, validation_split=0.2)

# Output:

30208/40000 [=====================>........] - ETA: 17s - loss: 0.1310 - accuracy: 0.9534
30464/40000 [=====================>........] - ETA: 17s - loss: 0.1313 - accuracy: 0.9533
30720/40000 [======================>.......] - ETA: 16s - loss: 0.1314 - accuracy: 0.9533
30976/40000 [======================>.......] - ETA: 16s - loss: 0.1310 - accuracy: 0.9534
31232/40000 [======================>.......] - ETA: 15s - loss: 0.1308 - accuracy: 0.9535
31488/40000 [======================>.......] - ETA: 15s - loss: 0.1305 - accuracy: 0.9536
31744/40000 [======================>.......] - ETA: 14s - loss: 0.1304 - accuracy: 0.9536
32000/40000 [=======================>......] - ETA: 14s - loss: 0.1305 - accuracy: 0.9535
32256/40000 [=======================>......] - ETA: 13s - loss: 0.1302 - accuracy: 0.9535
32512/40000 [=======================>......] - ETA: 13s - loss: 0.1300 - accuracy: 0.9536
32768/40000 [=======================>......] - ETA: 12s - loss: 0.1301 - accuracy: 0.9537
33024/40000 [=======================>......] - ETA: 12s - loss: 0.1299 - accuracy: 0.9537
33280/40000 [=======================>......] - ETA: 12s - loss: 0.1298 - accuracy: 0.9537
33536/40000 [========================>.....] - ETA: 11s - loss: 0.1296 - accuracy: 0.9538
33792/40000 [========================>.....] - ETA: 11s - loss: 0.1300 - accuracy: 0.9537
34048/40000 [========================>.....] - ETA: 10s - loss: 0.1301 - accuracy: 0.9537
34304/40000 [========================>.....] - ETA: 10s - loss: 0.1308 - accuracy: 0.9534
34560/40000 [========================>.....] - ETA: 9s - loss: 0.1316 - accuracy: 0.9532 
34816/40000 [=========================>....] - ETA: 9s - loss: 0.1316 - accuracy: 0.9532
35072/40000 [=========================>....] - ETA: 8s - loss: 0.1313 - accuracy: 0.9533
35328/40000 [=========================>....] - ETA: 8s - loss: 0.1313 - accuracy: 0.9532
35584/40000 [=========================>....] - ETA: 7s - loss: 0.1313 - accuracy: 0.9531
35840/40000 [=========================>....] - ETA: 7s - loss: 0.1314 - accuracy: 0.9530
36096/40000 [==========================>...] - ETA: 6s - loss: 0.1315 - accuracy: 0.9530
36352/40000 [==========================>...] - ETA: 6s - loss: 0.1320 - accuracy: 0.9527
36608/40000 [==========================>...] - ETA: 6s - loss: 0.1317 - accuracy: 0.9528
36864/40000 [==========================>...] - ETA: 5s - loss: 0.1315 - accuracy: 0.9529
37120/40000 [==========================>...] - ETA: 5s - loss: 0.1319 - accuracy: 0.9528
37376/40000 [===========================>..] - ETA: 4s - loss: 0.1316 - accuracy: 0.9529
37632/40000 [===========================>..] - ETA: 4s - loss: 0.1319 - accuracy: 0.9528
37888/40000 [===========================>..] - ETA: 3s - loss: 0.1317 - accuracy: 0.9529
38144/40000 [===========================>..] - ETA: 3s - loss: 0.1322 - accuracy: 0.9528
38400/40000 [===========================>..] - ETA: 2s - loss: 0.1324 - accuracy: 0.9527
38656/40000 [===========================>..] - ETA: 2s - loss: 0.1323 - accuracy: 0.9527
38912/40000 [============================>.] - ETA: 1s - loss: 0.1321 - accuracy: 0.9528
39168/40000 [============================>.] - ETA: 1s - loss: 0.1322 - accuracy: 0.9527
39424/40000 [============================>.] - ETA: 1s - loss: 0.1320 - accuracy: 0.9529
39680/40000 [============================>.] - ETA: 0s - loss: 0.1321 - accuracy: 0.9528
39936/40000 [============================>.] - ETA: 0s - loss: 0.1319 - accuracy: 0.9529
40000/40000 [==============================] - 76s 2ms/step - loss: 0.1319 - accuracy: 0.9529 - val_loss: 0.6290 - val_accuracy: 0.7915


# Program 3:

# Apply the code on 20_newsgroup data set we worked in the previous classes from sklearn.datasets import fetch_20newsgroups newsgroups_train = fetch_20newsgroups(subset='train', shuffle=True, categories=categories,)

# Program Description:

1. The first step is to import all the necessary libraries to import and read the dataset. The source code has been provided which is an imdb dataset. 
2. Here the dataset is changed and we gather the data from fetch_20 newsgroup and perform the analysis and construct the neural network for validating the data accordingly.
3. To introduce the embedding we need to import libraries to flatten and connect the dense layers with each other like embedding, layers, dropout, flatten.
4. The embedding dimension is provided which is 100 followed by pad sequences. The embedding syntax requires input for max length is 100
5. The dropout number used is 0.05.
6. Training is carried on 863 samples and validation on 216 samples.
7. The resulting accuracy is 57.32%.


# Program / Source Code: 

import os
import numpy as np
from keras.layers import Activation, Conv1D, Dense, Embedding, Flatten, Input, MaxPooling1D
from keras.models import Sequential
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
from sklearn.datasets import fetch_20newsgroups
from sklearn.datasets.base import get_data_home
from keras.metrics import categorical_accuracy
categories = ['alt.atheism', 'soc.religion.christian']
from sklearn.datasets import fetch_20newsgroups

dataset = fetch_20newsgroups(subset='train', shuffle=True, categories= categories, download_if_missing= False )
texts = dataset.data # Extract text
target = dataset.target # Extract target

print (target[:10])

print (len(texts))
print (len(target))
print (len(texts[0].split()))
print (texts[0])
print (target[0])
print (dataset.target_names[target[0]])

vocab_size = 20000

tokenizer = Tokenizer(num_words=vocab_size) # Setup tokenizer
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts) # Generate sequences


word_index = tokenizer.word_index
print('Found {:,} unique words.'.format(len(word_index)))

-Create inverse index mapping numbers to words
inv_index = {v: k for k, v in tokenizer.word_index.items()}

-Print out text again
for w in sequences[0]:
    x = inv_index.get(w)
    print(x,end = ' ')

max_length = 100
data = pad_sequences(sequences, maxlen=max_length)

from keras.utils import to_categorical
labels = to_categorical(np.asarray(target))




embedding_dim = 100 # We use 100 dimensional glove vectors

word_index = tokenizer.word_index
nb_words = min(vocab_size, len(word_index)) # How many words are there actually

embedding_matrix = np.zeros((nb_words, embedding_dim))


-Loop over all words in the word index
for word, i in word_index.items():
    # If we are above the number of words we want to use we do nothing
    if i >= vocab_size:
        continue

print (embedding_matrix[100])
model = Sequential()
model.add(Embedding(vocab_size,
                    embedding_dim,
                    input_length=max_length,
                    weights = [embedding_matrix],
                    trainable = False))

model.add(Conv1D(128, 3, activation='relu'))
model.add(MaxPooling1D(3))
model.add(Conv1D(128, 3, activation='relu'))
model.add(MaxPooling1D(3))
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dense(2, activation='softmax'))
model.summary()
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=[categorical_accuracy])

model.fit(data, labels, validation_split=0.2, epochs=20)

# Output:

224/863 [======>.......................] - ETA: 0s - loss: 0.6885 - categorical_accuracy: 0.5491
416/863 [=============>................] - ETA: 0s - loss: 0.6865 - categorical_accuracy: 0.5577
608/863 [====================>.........] - ETA: 0s - loss: 0.6827 - categorical_accuracy: 0.5740
800/863 [==========================>...] - ETA: 0s - loss: 0.6854 - categorical_accuracy: 0.5625
863/863 [==============================] - 0s 320us/step - loss: 0.6852 - categorical_accuracy: 0.5632 - val_loss: 0.6947 - val_categorical_accuracy: 0.5231
Epoch 20/20

 32/863 [>.............................] - ETA: 0s - loss: 0.6705 - categorical_accuracy: 0.6250
224/863 [======>.......................] - ETA: 0s - loss: 0.6938 - categorical_accuracy: 0.5268
416/863 [=============>................] - ETA: 0s - loss: 0.6893 - categorical_accuracy: 0.5457
608/863 [====================>.........] - ETA: 0s - loss: 0.6885 - categorical_accuracy: 0.5493
768/863 [=========================>....] - ETA: 0s - loss: 0.6857 - categorical_accuracy: 0.5612
863/863 [==============================] - 0s 332us/step - loss: 0.6852 - categorical_accuracy: 0.5632 - val_loss: 0.6946 - val_categorical_accuracy: 0.5231

# Program 4:

Plot the loss and accuracy using history object
Predict over one sample of data and check what will be the prediction for that
Plot loss and accuracy in Tensorboard

# Program Description:

1. IN step 1 we load the imdb data.
2. Import the libraries required to plot the data for validation accuracy and validation loss.
3. We create train labels and test labels.
4. Then create parameters for validating the x_train and y_train.
5. Use dropout by introducing the sequential model and embedding layers using regularizers and dropout 0.5. 
6. The number of epochs is 5 and the batch size is 256.
7. Then we compile the model and print the results for test loss and test accuracy which is 59% and 85% respectively. 
8. The final step is to write the syntax for validation accuracy and validation loss.
9. This is followed by testing how well the model predicted values. 

# Program/ Source Code:
 
import os
from operator import itemgetter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings

from keras.datasets import imdb

plt.style.use('ggplot')

import tensorflow as tf

from keras import models, regularizers, layers, optimizers, losses, metrics
from keras.models import Sequential
from keras.layers import Dense
from keras.utils import np_utils, to_categorical
from keras.models import Sequential
from keras import layers
from keras.preprocessing.text import Tokenizer
import pandas as pd
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
import re
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from keras.preprocessing.sequence import pad_sequences
from keras.layers import Dense , Input , LSTM , Embedding, Dropout , Activation, GRU, Flatten
from keras.layers import Bidirectional, GlobalMaxPool1D
from keras.models import Model, Sequential
from keras.layers import Convolution1D
from keras import initializers, regularizers, constraints, optimizers, layers
# LOAD IMDB DATA

(train_data, train_labels), (test_data, test_labels) = imdb.load_data(
num_words=10000)
print("train_data ", train_data.shape)
print("train_labels ", train_labels.shape)

print("test_data ", test_data.shape)
print("test_labels ", test_labels.shape)

print("Maximum value of a word index ")
print(max([max(sequence) for sequence in train_data]))
print("Maximum length num words of review in train ")
print(max([len(sequence) for sequence in train_data]))

word_index = imdb.get_word_index()

reverse_word_index = dict(
[(value, key) for (key, value) in word_index.items()])

decoded_review = ' '.join(
[reverse_word_index.get(i - 3, '?') for i in train_data[123]])

print(decoded_review)

def vectorize_sequences(sequences, dimension=10000):
    results = np.zeros((len(sequences), dimension))
    for i, sequence in enumerate(sequences):
        results[i, sequence] = 1.
    return results

x_train = vectorize_sequences(train_data)
x_test = vectorize_sequences(test_data)

print("x_train ", x_train.shape)
print("x_test ", x_test.shape)

y_train = np.asarray(train_labels).astype('float32')
y_test = np.asarray(test_labels).astype('float32')
print("y_train ", y_train.shape)
print("y_test ", y_test.shape)

x_val = x_train[:10000]
partial_x_train = x_train[10000:]
y_val = y_train[:10000]
partial_y_train = y_train[10000:]

print("x_val ", x_val.shape)
print("partial_x_train ", partial_x_train.shape)
print("y_val ", y_val.shape)
print("partial_y_train ", partial_y_train.shape)
-Use of DROPOUT
model = models.Sequential()
model.add(layers.Dense(16, kernel_regularizer=regularizers.l1(0.001), activation='relu', input_shape=(10000,)))
model.add(layers.Dropout(0.5))
model.add(layers.Dense(16, kernel_regularizer=regularizers.l1(0.001),activation='relu'))
model.add(layers.Dropout(0.5))
model.add(layers.Dense(1, activation='sigmoid'))

NumEpochs = 5
BatchSize = 256

model.compile(optimizer='rmsprop', loss='binary_crossentropy', metrics=['acc'])

history = model.fit(partial_x_train, partial_y_train, epochs=NumEpochs, batch_size=BatchSize, validation_data=(x_val, y_val))

results = model.evaluate(x_test, y_test)
print("_"*100)
print("Test Loss and Accuracy")
print("results ", results)
history_dict = history.history
history_dict.keys()

-VALIDATION LOSS curves

plt.clf()
history_dict = history.history
loss_values = history_dict['loss']
val_loss_values = history_dict['val_loss']
epochs = range(1, (len(history_dict['loss']) + 1))
plt.plot(epochs, loss_values, 'bo', label='Training loss')
plt.plot(epochs, val_loss_values, 'b', label='Validation loss')
plt.title('Training and validation loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

-VALIDATION ACCURACY curves

plt.clf()
acc_values = history_dict['acc']
val_acc_values = history_dict['val_acc']
epochs = range(1, (len(history_dict['acc']) + 1))
plt.plot(epochs, acc_values, 'bo', label='Training acc')
plt.plot(epochs, val_acc_values, 'b', label='Validation acc')
plt.title('Training and validation accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

-PREDICT

print(model.predict(x_test))

# Output:

23392/25000 [===========================>..] - ETA: 0s
23776/25000 [===========================>..] - ETA: 0s
24192/25000 [============================>.] - ETA: 0s
24576/25000 [============================>.] - ETA: 0s
24992/25000 [============================>.] - ETA: 0s
25000/25000 [==============================] - 3s 116us/step
____________________________________________________________________________________________________
Test Loss and Accuracy
results  [0.5922743600845337, 0.8584399819374084]
[[0.28785622]
 [0.896608  ]
 [0.762416  ]
 ...
 [0.16166635]
 [0.12797238]
 [0.37463215]]

Process finished with exit code 0

