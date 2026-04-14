import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import os
import time

def unpickle(file):
    import pickle
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict

# load dataset
file = unpickle("data_batch_1")
train_images = file[b'data']
train_labels = file[b'labels']
for i in range(2, 6):
    file = unpickle(f"data_batch_{i}")
    train_images = np.concatenate([train_images, file[b'data']])
    train_labels = np.concatenate([train_labels, file[b'labels']])
file = unpickle("test_batch")
test_images = file[b'data']
test_labels = file[b'labels']

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# data needs reshaped and transformed
train_images = train_images.reshape(50000, 3, 32, 32)
train_images = np.transpose(train_images, (0, 2, 3, 1))
test_images = test_images.reshape(10000, 3, 32, 32)
test_images = np.transpose(test_images, (0, 2, 3, 1))

# make tensor slices
train_ds = tf.data.Dataset.from_tensor_slices((train_images, train_labels))
test_ds = tf.data.Dataset.from_tensor_slices((test_images, test_labels))

'''
# preprocessing
plt.figure(figsize=(32, 32))
for i, (image, label) in enumerate(train_ds.take(20)):
    ax=plt.subplot(5, 5, i+1)
    plt.imshow(image)
    plt.title(class_names[label.numpy()])
    plt.axis('off')
plt.show()'''

# idk
def process_image(image, label):
    image=tf.image.per_image_standardization(image)
    image=tf.image.resize(image, (32, 32))

    return image, label

# data pipeline
train_ds_size=tf.data.experimental.cardinality(train_ds).numpy()
test_ds_size=tf.data.experimental.cardinality(test_ds).numpy()
print('Train size:', train_ds_size)
print('Test size:', test_ds_size)

train_ds=(train_ds
          .map(process_image)
          .shuffle(buffer_size=train_ds_size)
          .batch(batch_size=32, drop_remainder=True)
          )
test_ds=(test_ds
         .map(process_image)
         .shuffle(buffer_size=test_ds_size)
         .batch(batch_size=32, drop_remainder=True)
         )

# Model Architecture
model=keras.models.Sequential([
    # layer 1, conv + pool: 48 kernels
    keras.layers.Conv2D(filters=48, kernel_size=(3,3), strides=(1,1), activation='relu', input_shape=(32,32,3)),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPool2D(pool_size=(2,2)),

    # layer 2, conv + pool: 96 kernels
    keras.layers.Conv2D(filters=96, kernel_size=(3,3), strides=(1,1), activation='relu', padding="same"),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPool2D(pool_size=(2,2)),

    # layer 3, conv: 192 kernels
    keras.layers.Conv2D(filters=192, kernel_size=(3,3), strides=(1,1), activation='relu', padding="same"),
    keras.layers.BatchNormalization(),

    # layer 4, conv: 192 kernels
    keras.layers.Conv2D(filters=192, kernel_size=(3,3), strides=(1,1), activation='relu', padding="same"),
    keras.layers.BatchNormalization(),

    # layer 5, conv + pool: 256 kernels
    keras.layers.Conv2D(filters=256, kernel_size=(3,3), strides=(1,1), activation='relu', padding="same"),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPool2D(pool_size=(2,2)),
    
    keras.layers.Flatten(),

    # layer 6 full
    #keras.layers.Dense(512,activation='relu'),
    #keras.layers.Dropout(0.5),

    # layer 7 full
    keras.layers.Dense(256,activation='relu'),
    keras.layers.Dropout(0.5),

    # 10 way softmax output
    keras.layers.Dense(10,activation='softmax')    
])

# training
model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer=tf.optimizers.SGD(lr=0.001),
    metrics=['accuracy']
    )
model.summary()

history = model.fit(
    train_ds,
    epochs=50,
    validation_data=test_ds,
    validation_freq=1
)

model.history.history.keys()

# plots
f, ax = plt.subplots(2,1,figsize=(10,10))

ax[0].plot(model.history.history['loss'], color='b', label='Training Loss')
ax[0].plot(model.history.history['val_loss'], color='r', label='Validation Loss')
ax[1].plot(model.history.history['accuracy'], color='b', label='Training Accuracy')
ax[1].plot(model.history.history['val_accuracy'], color='r', label='Validation Accuracy')
plt.legend()

print('Accuracy Score ', np.max(history.history['val_accuracy']))

plt.show()

# help from https://www.kaggle.com/code/vortexkol/alexnet-cnn-architecture-on-tensorflow-beginner
