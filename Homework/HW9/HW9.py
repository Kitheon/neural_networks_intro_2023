from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Dense, Input, Flatten,\
                                    Reshape, LeakyReLU as LR,\
                                    Activation, Dropout
from tensorflow.keras.models import Model, Sequential
from matplotlib import pyplot as plt
from IPython import display # If using IPython, Colab or Jupyter
import numpy as np
import seaborn as sns
from sklearn import metrics

(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train/255.0
x_test = x_test/255.0

# # Plot image data from x_train
# plt.imshow(x_train[0], cmap = "gray")
# plt.show()
HIDDEN_UNITS = 15

encoder = Sequential([
    Flatten(input_shape = (28, 28)),
    Dense(HIDDEN_UNITS),
    LR()
])

decoder = Sequential([
    Dense(784, input_shape = (HIDDEN_UNITS,)),
    Activation("sigmoid"),
    Reshape((28, 28))
])

img = Input(shape = (28, 28))
latent_vector = encoder(img)
output = decoder(latent_vector)
model = Model(inputs = img, outputs = output)
model.compile("nadam", loss = "binary_crossentropy")
EPOCHS = 20

# for epoch in range(EPOCHS):  
#     if epoch == EPOCHS - 1:
#         fig, axs = plt.subplots(4, 4)
#         rand = x_test[np.random.randint(0, 10000, 16)].reshape((4, 4, 1, 28, 28))  

#         for i in range(4):
#             for j in range(4):
#                 axs[i, j].imshow(model.predict(rand[i, j])[0], cmap = "gray")
#                 axs[i, j].axis("off")

#         plt.subplots_adjust(wspace = 0, hspace = 0)
#         plt.show()
#     print("-----------", "EPOCH", epoch, "-----------")
#     model.fit(x_train, x_train)

model.fit(x_train, x_train, epochs=EPOCHS)

# print first 16 decoded numbers
fig, axs = plt.subplots(4, 4)
for i in range(4):
    for j in range(4):
        axs[i, j].imshow(x_train[4*i+j].reshape(28, 28), cmap = "gray")
        #axs[i, j].imshow(model.predict(x_train[4*i+j].reshape(1, 28, 28))[0], cmap = "gray")
        axs[i, j].axis("off")
plt.subplots_adjust(wspace = 0, hspace = 0)
plt.show()

# for layer in model.layers:
#     print(layer.get_config(), layer.get_weights())
print(model.layers[1].get_weights()[0])

# # get weights converging to each neuron
# pics = []
# fig, axs = plt.subplots(HIDDEN_UNITS//5 + 1, 5)
# for i in range(HIDDEN_UNITS):
#     pics.append([])
#     for weights in model.layers[1].get_weights()[0]:
#         pics[i].append(weights[i])
#     print(pics[i])
#     arr = np.array(pics[i])
#     arr = arr.reshape(28, 28)
#     axs[i//5, i%5].imshow(arr, cmap = "gray")
#     axs[i//5, i%5].axis("off")
#     if i == HIDDEN_UNITS - 1:
#         for j in range(5):
#             axs[i//5 + 1, j].axis("off")
# plt.subplots_adjust(wspace = 0, hspace = 0)
# plt.show()
    

model.layers[1]

# get encoded images
x_train = model.predict(x_train)
x_test = model.predict(x_test)
# for i in range(len(x_train)):
#     x_train[i] = model.predict(x_train[i].reshape(1, 28, 28))
# for i in range(len(x_test)):
#     x_test[i] = model.predict(x_test[i].reshape(1, 28, 28))

# train classifier
model2 = Sequential([
    Flatten(input_shape = (28, 28)),
    Dense(10, activation="softmax")
])
model2.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
model2.fit(x_train, y_train, epochs=EPOCHS, validation_split=0.1)

# make a confusion matrix
pred1 = model2.predict(x_test)
pred = []
for i in range(len(pred1)):
    pred.append(np.argmax(pred1[i]))
cm = metrics.confusion_matrix(y_test, pred)

# Normalise
cmn = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
fig, ax = plt.subplots(figsize=(10,10))
target_names = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
sns.heatmap(cmn, annot=True, fmt='.2f', xticklabels=target_names, yticklabels=target_names)
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.show()


# plotting
y = [0.773, 0.856,  0.885,  0.904,  0.914,  0.937,  0.933,  0.936,  0.936]
x = [5,     6,      7,      8,      10,     15,     20,     30,     60]
plt.plot(x, y)
plt.xlabel("Hidden Units")
plt.ylabel("Accuracy")
plt.show()



# help from https://towardsdatascience.com/how-to-make-an-autoencoder-2f2d99cd5103
# confusion matrix: https://stackoverflow.com/questions/35572000/how-can-i-plot-a-confusion-matrix