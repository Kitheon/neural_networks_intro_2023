import tensorflow as tf
import tensorflow_transform as tft
from matplotlib import pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

# get the training images
objects = tf.keras.datasets.mnist
(training_images, training_labels), (test_images, test_labels) = objects.load_data()
numImages, w, h = training_images.shape
train_img = training_images
training_images = np.reshape(training_images, (training_images.shape[0], 28*28))

n_components = 30
  
# calculate pca, eigenvectors, and eigenvalues
pca = PCA(n_components=n_components, svd_solver="auto", whiten=True).fit(training_images)
eigenfaces = pca.components_.reshape((n_components, h, w))
eigenvalues = pca.explained_variance_

# show 1 of each digit
dince = []
fig = plt.figure()
plt.subplot_tool()
plt.title("Digits 0-9")
plt.axis('off')
for i in range(10):
    ax = fig.add_subplot(5, 2, i+1)
    ax.axis('off')
    ax.imshow(train_img[np.where(training_labels == i)[0][0]])
    dince.append(np.where(training_labels == i)[0][0])
plt.show()

# show eigenvectors
fig = plt.figure()
plt.subplot_tool()
for i in range(n_components):
    ax = fig.add_subplot(5, 6, i+1)
    ax.set_title(str(i + 1))
    ax.axis('off')
    ax.imshow(eigenfaces[i])
plt.show()

# plot eigenvalues
x = [i+1 for i in range(0, 30)]
y = eigenvalues
plt.xlabel("K'th Largest Eigenvalue")
plt.ylabel("Eigenvalue")
plt.title("Top 30 Eigenvalues")
plt.scatter(x, y)
plt.show()

# project eigenvectors onto digit matrices
TP = 30
projectionBook = []
for i in range(10):
    u = np.array(training_images[dince[i]])
    eigenfaces = eigenfaces.reshape(n_components, 28*28)
    v = np.array(eigenfaces)
    vnorms = []
    for i in range(TP):
        vnorms.append(np.sqrt(sum(v[i]**2)))
    projections = []
    for i in range(TP):
        projections.append((np.dot(u, v[i])/vnorms[i]**2)*v[i])
    projectionBook.append(projections)

# plot projections
for i in range(len(projectionBook)):
    fig = plt.figure()
    plt.subplot_tool()
    projectionBook[i] = np.reshape(projectionBook[i], (TP, 28, 28))
    for j in range(len(projectionBook[i])):
        ax = fig.add_subplot(5, 6, j+1)
        ax.axis('off')
        ax.set_title(j + 1)
        ax.imshow(projectionBook[i][j])
    plt.show()

# reconstruct eigenface
fig = plt.figure()
plt.subplot_tool()
for i in range(len(projectionBook)):
    reconstructedImage = projectionBook[i][0]
    for j in range(1, TP):
        reconstructedImage = reconstructedImage + projectionBook[i][j]
    ax = fig.add_subplot(4, 3, i + 1)
    flatReconstructedImage = np.reshape(reconstructedImage, (28*28))
    ax.set_title("MSE = " +
                 str(round(mean_squared_error(training_images[dince[i]], flatReconstructedImage), 3)))
    ax.axis('off')
    ax.imshow(reconstructedImage)
plt.show()


