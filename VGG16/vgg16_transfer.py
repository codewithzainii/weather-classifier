import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense, Conv2D, MaxPooling2D, Flatten
from sklearn.model_selection import train_test_split
import cv2
from keras.models import load_model
CSV_PATH = r'D:\PyLab-Tasks\ANND_Fall2026\Images224_sample100.csv'
W, H, C = 224, 224, 3
NUM_CLASSES = 4   
data = pd.read_csv(CSV_PATH)
Y = data.iloc[:, 0].values          # first column = label
X = data.iloc[:, 1:].values         # remaining columns pixxels
X = X.reshape((-1, H, W, C))
Xtrain, Xtest, Ytrain, Ytest = train_test_split(X, Y, test_size=0.2, random_state=42)
print(Xtrain.shape)   # (n_train, 224, 224, 3)
print(Xtest.shape)    # (n_test, 224, 224, 3)
Ytrain = to_categorical(Ytrain, NUM_CLASSES)
Ytest = to_categorical(Ytest, NUM_CLASSES)
Xtrain = Xtrain.astype('float32') / 255
Xtest = Xtest.astype('float32') / 255
VgA = Sequential()
VgA.add(Conv2D(64, (3, 3), activation='relu', padding='same', input_shape=(224, 224, 3)))
VgA.add(MaxPooling2D((2, 2)))
VgA.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
VgA.add(MaxPooling2D((2, 2)))
VgA.add(Conv2D(256, (3, 3), activation='relu', padding='same'))
VgA.add(MaxPooling2D((2, 2)))
VgA.add(Conv2D(512, (3, 3), activation='relu', padding='same'))
VgA.add(MaxPooling2D((2, 2)))
VgA.add(Conv2D(512, (3, 3), activation='relu', padding='same'))
VgA.add(MaxPooling2D((2, 2)))
VgA.add(Flatten())
VgA.add(Dense(4096, activation='relu'))
VgA.add(Dense(NUM_CLASSES, activation='softmax'))
VgA.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
print(VgA.summary())
result = VgA.fit(Xtrain, Ytrain, batch_size=32, epochs=150, verbose=1)
VgA.save('my_VGG16_model_224.keras')
loss, acc = VgA.evaluate(Xtest, Ytest)
print('Loss:', loss)
print('Accuracy:', acc)
pd.DataFrame(result.history).plot()
plt.show()


model = load_model(r'D:\PyLab-Tasks\my_VGG16_model_224.keras')  

labels = {0: 'cloudy', 1: 'Shine', 2: 'Rain', 3: 'Sunrise'}

image = cv2.imread(r'D:\PyLab-Tasks\ANND_Fall2026\weather_dataset_500_per_class\Rain\rain248.jpg')
image = cv2.resize(image, (224, 224))
test_img = np.expand_dims(image, axis=0).astype('float32') / 255

p = model.predict(test_img)
print(p)
print('Prediction:', labels[np.argmax(p)])