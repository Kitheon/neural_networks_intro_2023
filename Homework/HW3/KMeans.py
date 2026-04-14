import tensorflow as tf
from sklearn.cluster import KMeans
import numpy as np
from matplotlib import pyplot as plt

# get the training images
objects = tf.keras.datasets.mnist
(training_images, training_labels), (test_images, test_labels) = objects.load_data()
numImages, w, h = training_images.shape
train_img = training_images
training_images = np.reshape(training_images, (training_images.shape[0], 28*28))

# perform KMeans
kmeans = KMeans(n_clusters=20)
kmeans.fit(training_images)
centroids = kmeans.cluster_centers_

# reshape images
images = []
for centroid in centroids:
    image = np.reshape(centroid, (28, 28))
    images.append(image)

# plot images
fig = plt.figure()
for i in range(len(images)):
    ax = fig.add_subplot(5, 6, i + 1)
    ax.axis('off')
    ax.imshow(images[i])
plt.show()

