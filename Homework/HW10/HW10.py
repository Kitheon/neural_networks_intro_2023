from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Dense, Input, Flatten,\
                                    Reshape, LeakyReLU as LR,\
                                    Activation, Dropout
import keras
from tensorflow.keras.models import Model, Sequential
from matplotlib import pyplot as plt
from IPython import display # If using IPython, Colab or Jupyter
import numpy as np
import seaborn as sns
from sklearn import metrics

# DATA
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train/255.0
x_test = x_test/255.0

# ARCHITECTURE
model = Sequential([
    # C1 Convolution 6@28x28
    keras.layers.Conv2D(filters = 6, kernel_size = (5, 5), padding = 'same',
                        activation = 'relu', input_shape = (28, 28, 1)),

    # S2 Subsampling 6@14x14
    keras.layers.MaxPooling2D(pool_size = (2, 2)),

    # C3 Convolution 16@10x10
    keras.layers.Conv2D(filters = 16, kernel_size = (5, 5), activation = 'relu'),

    # S4 Subsampling 16@5x5
    keras.layers.MaxPooling2D(pool_size = (2, 2)),
    keras.layers.Flatten(),

    # C5 Full Connection 120
    keras.layers.Dense(120, activation = 'relu'),

    # F6 Full Connection 84
    keras.layers.Dense(84, activation = 'relu'),

    # Output
    keras.layers.Dense(10, activation = 'softmax')
])

# TRAIN
model.compile(loss = "sparse_categorical_crossentropy", optimizer = 'adam', metrics = ['accuracy'])
history = model.fit(x_train, y_train, epochs=20, validation_split = 0.1)

# PLOT
loss = history.history['loss']
accuracy = history.history['accuracy']
val_loss = history.history['val_loss']
val_accuracy = history.history['val_accuracy']
epochs = np.arange(20)

plt.ylabel('Loss')
plt.xlabel('Epochs')
plt.plot(epochs, loss)
plt.show()
plt.ylabel('Accuracy')
plt.xlabel('Epochs')
plt.plot(epochs, accuracy)
plt.show()
plt.ylabel('Validation Loss')
plt.xlabel('Epochs')
plt.plot(epochs, val_loss)
plt.show()
plt.ylabel('Validation Accuracy')
plt.xlabel('Epochs')
plt.plot(epochs, val_accuracy)
plt.show()

# CONFUSION MATRIX TEST
# make a confusion matrix
pred1 = model.predict(x_test)
pred = []
for i in range(len(pred1)):
    pred.append(np.argmax(pred1[i]))
cm = metrics.confusion_matrix(y_test, pred)

# Normalize
cmn = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
fig, ax = plt.subplots(figsize=(10,10))
target_names = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
sns.heatmap(cmn, annot=True, fmt='.2f', xticklabels=target_names, yticklabels=target_names)
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.show()

# CONFUSION MATRIX TRAIN
# make a confusion matrix
pred1 = model.predict(x_train)
pred = []
for i in range(len(pred1)):
    pred.append(np.argmax(pred1[i]))
cm = metrics.confusion_matrix(y_train, pred)
 
# Normalize
cmn = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
fig, ax = plt.subplots(figsize=(10,10))
target_names = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
sns.heatmap(cmn, annot=True, fmt='.2f', xticklabels=target_names, yticklabels=target_names)
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.show()
