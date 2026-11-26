import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense, Conv2D, MaxPooling2D, Flatten
from sklearn.model_selection import train_test_split
CSV_PATH = r'D:\PyLab-Tasks\ANND_Fall2026\Images28.csv'
W, H, C = 28, 28, 3
data = pd.read_csv(CSV_PATH, header=None)
Y = data.iloc[:, 0].values          # first column = label
X = data.iloc[:, 1:].values         # remaining columns = pixels
X = X.reshape((-1, H, W, C))
# Split into train/test (no separate test csv, so split 80/20)
Xtrain, Xtest, Ytrain, Ytest = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y
)
print(Xtrain.shape)   # (n_train, 28, 28, 3)
print(Xtest.shape)    # (n_test, 28, 28, 3)
NUM_CLASSES = 4   # cloudy, Shine, Rain, Sunrise
Ytrain = to_categorical(Ytrain, NUM_CLASSES)
Ytest = to_categorical(Ytest, NUM_CLASSES)
Xtrain = Xtrain.astype('float32') / 255
Xtest = Xtest.astype('float32') / 255
cnn = Sequential()
cnn.add(Conv2D(32, (5, 5), activation='relu', input_shape=(28, 28, 3)))
cnn.add(MaxPooling2D((2, 2)))
cnn.add(Conv2D(64, kernel_size=(3, 3), activation='relu', padding='valid', strides=(2, 2)))
cnn.add(MaxPooling2D((2, 2)))
cnn.add(Flatten())
cnn.add(Dense(NUM_CLASSES, activation='softmax'))
cnn.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
result = cnn.fit(Xtrain, Ytrain, batch_size=100, epochs=30, verbose=1)
cnn.save('my_CNN_model_28.keras')
print(cnn.summary())
loss, acc = cnn.evaluate(Xtest, Ytest)
print('Loss:', loss)
print('Accuracy:', acc)
pd.DataFrame(result.history).plot()
plt.show()
import tensorflow as tf
import cv2
model1 = tf.keras.models.load_model('my_CNN_model_28.keras')
import os
import glob
test_folder = r'D:\PyLab-Tasks\ANND_Fall2026\weather_dataset_500_per_class\cloudy'
test_image_path = glob.glob(os.path.join(test_folder, '*.jpg'))[0]
print('Using test image:', test_image_path)
image = cv2.imread(test_image_path)
image1 = cv2.resize(image, (28, 28))
test_img = np.expand_dims(image1, axis=0).astype('float32') / 255
p = model1.predict(test_img)
print(p)
labels = {0: 'cloudy', 1: 'Shine', 2: 'Rain', 3: 'Sunrise'}
ind = np.argmax(p)
print(labels[ind])