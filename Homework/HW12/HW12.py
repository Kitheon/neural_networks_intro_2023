import numpy as np
import tensorflow as tf
from keras import layers, models
from sklearn.cluster import KMeans
from keras.datasets import mnist
from keras.layers import Layer
from keras import backend as K
from keras.layers import Dense, Flatten
from keras.losses import binary_crossentropy
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn import metrics

# KMeans
# get the training images
objects = tf.keras.datasets.mnist
(training_images, training_labels), (test_images, test_labels) = objects.load_data()
numImages, w, h = training_images.shape
train_img = training_images
training_images2 = np.reshape(training_images, (training_images.shape[0], 28*28))

# perform KMeans
# kmeans = KMeans(n_clusters=40)
# kmeans.fit(training_images2)
# centroids = kmeans.cluster_centers_

class RBFLayer(Layer):
    def __init__(self, units, gamma, **kwargs):
        super(RBFLayer, self).__init__(**kwargs)
        self.units = units
        self.gamma = K.cast_to_floatx(gamma)

    def build(self, input_shape):
        self.mu = self.add_weight(name='mu',
                                  shape=(self.units, input_shape[1]),
                                  initializer='uniform',
                                  trainable=True,
                                  #initializer=tf.keras.initializers.Constant(centroids)
                                  )
        super(RBFLayer, self).build(input_shape)

    def call(self, inputs):
        # print(K.expand_dims(inputs, axis=1).shape)
        # print(self.mu.shape)
        diff = K.expand_dims(inputs, axis=1) - self.mu
        l2 = K.sum(K.pow(diff, 2), axis=2)
        res = K.exp(-1 * self.gamma * l2)
        return res

    def compute_output_shape(self, input_shape):
        print("compute_output_shape", input_shape[0], self.units)
        return (input_shape[0], self.units)
    
# def rbf_activation(x):
#     # print(x)
#     # print(centroids)
#     # l2 = np.linalg.norm(x - centroids, ord=2) ** 2
#     # inner = -1*l2 / (2*28*28)
#     # return K.exp(inner)
#     return K.exp(-1 * 1.0 * x**2)

model = models.Sequential()
model.add(Flatten(input_shape=(28, 28)))
#model.add(RBFLayer(40, 0.5))
model.add(Dense(40, activation=rbf_activation))
print("output shape", RBFLayer(40, 0.5).compute_output_shape(training_images2.shape))
model.add(Dense(10, activation='softmax', name='output'))

model.summary()

model.compile(optimizer='rmsprop', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history = model.fit(training_images, training_labels, batch_size=256, epochs=1)
for layer in model.layers: print(layer.get_config(), layer.get_weights())

# help from https://www.kaggle.com/code/residentmario/radial-basis-networks-and-custom-keras-layers

# CONFUSION MATRIX TEST
# make a confusion matrix
pred1 = model.predict(test_images)
pred = []
for i in range(len(pred1)):
    pred.append(np.argmax(pred1[i]))
cm = metrics.confusion_matrix(test_labels, pred)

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
pred1 = model.predict(training_images)
pred = []
for i in range(len(pred1)):
    pred.append(np.argmax(pred1[i]))
cm = metrics.confusion_matrix(training_labels, pred)
 
# Normalize
cmn = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
fig, ax = plt.subplots(figsize=(10,10))
target_names = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
sns.heatmap(cmn, annot=True, fmt='.2f', xticklabels=target_names, yticklabels=target_names)
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.show()