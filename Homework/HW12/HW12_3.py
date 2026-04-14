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
kmeans = KMeans(n_clusters=40)
kmeans.fit(training_images2)
centroids = kmeans.cluster_centers_

class RBFLayer(Layer):
    def __init__(self, units, gamma, **kwargs):
        super(RBFLayer, self).__init__(**kwargs)
        self.units = units
        self.gamma = K.cast_to_floatx(gamma)

    def build(self, input_shape):
#         print(input_shape)
#         print(self.units)
        self.mu = self.add_weight(name='mu',
                                  shape=(int(input_shape[1]), self.units),
                                  #initializer='uniform',
                                  initializer=tf.keras.initializers.Constant(centroids),
                                  trainable=True)
        super(RBFLayer, self).build(input_shape)

    def call(self, inputs):
        diff = K.expand_dims(inputs) - self.mu
        l2 = K.sum(K.pow(diff, 2), axis=1)
        res = K.exp(-1 * self.gamma * l2)
        return res

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.units)

X = training_images
yList = []
for i in range(10):
    yList.append((training_labels == i).astype(int))


modelList = []
for i in range(10):
    modelList.append(models.Sequential())
    modelList[i].add(Flatten(input_shape=(28, 28)))
    modelList[i].add(RBFLayer(10, 0.5))
    modelList[i].add(Dense(1, activation='sigmoid', name='foo'))
    modelList[i].compile(optimizer='rmsprop', loss=binary_crossentropy, metrics=['accuracy'])

histories = []
for i in range(10):
    y = yList[i]
    histories.append(modelList[i].fit(X, y, batch_size=256, epochs=2))

preds = modelList[8].predict(test_images)
pred1 = (preds >= 0.5).astype(int)






# CONFUSION MATRIX TEST
# make a confusion matrix
preds = []
pred1 = []
for i in range(10):
    preds.append(modelList[i].predict(test_images))
print(modelList[1].predict(test_images))
print(test_labels[5])
for i in range(10):
    print(preds[i][5])
for i in range(len(test_images)):
    pred = []
    for j in range(10):
        pred.append(preds[j][i])
    pred1.append(pred)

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

print("train")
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