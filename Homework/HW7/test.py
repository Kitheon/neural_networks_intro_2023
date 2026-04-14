import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist

class NeuralNetwork:
    def __init__(self, layers, alpha=0.1):
        # initialize weights, network architecture, and learning rate
        self.weights = []
        self.layers = layers
        self.alpha = alpha
        self.loss = []
        self.epoch = []

        # generate random values for weights
        for i in range(len(layers) - 2):
            w = np.random.randn(layers[i] + 1, layers[i + 1] + 1)
            self.weights.append(w / np.sqrt(layers[i]))
        w = np.random.randn(layers[-2] + 1, layers[-1])
        self.weights.append(w / np.sqrt(layers[-2]))

    # define sigmoid function
    def sigmoid(self, x):
        return 1.0 / (1 + np.exp(-x))

    # define derivative of sigmoid function
    def sigmoid_deriv(self, x):
        return x*(1-x)

    # train the neural network
    def fit(self, X, y, epochs=1000, displayUpdate=100):
        X = np.c_[X, np.ones((X.shape[0]))]
        # loop over the desired number of epochs
        for epoch in range(epochs):
            # loop over each data point and train
            for(x, target) in zip(X, y):
                self.fit_partial(x, target)

            # for plotting learning rate
            loss = self.calculate_loss(X, y)
            self.loss.append(loss)
            
            # display an update every displayUpdate epochs
            if epoch == 0 or (epoch+1) % displayUpdate == 0:
                loss = self.calculate_loss(X, y)
                print("[INFO] epoch={}, loss={:.7f}".format(
                    epoch + 1, loss))

    # construct a list of output activations for each layer       
    def fit_partial(self, x, y):
        A = [np.atleast_2d(x)]
        
        # Forward propagation
        for layer in range(len(self.weights)):
            # feedforward activation on current layer to get net input
            net = A[layer].dot(self.weights[layer])
            # get net output by applying sigmoid function on net input
            out = self.sigmoid(net)
            # add the net output to the list of activations
            A.append(out)

        # Backward propagation
        # first comput difference between prediction and true target value
        error = A[-1] - y

        # now apply chain rule
        D = [error * self.sigmoid_deriv(A[-1])]
        for layer in np.arange(len(A) - 2, 0, -1):
            delta = D[-1].dot(self.weights[layer].T)
            delta = delta * self.sigmoid_deriv(A[layer])
            D.append(delta)

        # reverse deltas because we looped in reverse order
        D = D[::-1]

        # Weight Update
        for layer in range(len(self.weights)):
            self.weights[layer] += -self.alpha * A[layer].T.dot(D[layer])

    # predict a value given x inputs        
    def predict(self, X, addBias=True):
        # initialize output prediction as the input features
        p = np.atleast_2d(X)
        if addBias:
            p = np.c_[p, np.ones((p.shape[0]))]

        # loop over all layers in network
        for layer in range(len(self.weights)):
            p = self.sigmoid(np.dot(p, self.weights[layer]))
            
        return p
    
    # make predictions for the input data to compute the loss
    def calculate_loss(self, X, targets):
        targets = np.atleast_2d(targets)
        predictions = self.predict(X, addBias=False)
        loss = 0.5 * np.sum((predictions - targets) ** 2)
        return loss

    # print the weights and biases in raw format
    def print_info(self):
        print(self.weights)

    # plot a graph of the loss over each epoch
    def show_learning(self):
        xAxis = np.arange(1, len(self.loss) + 1)
        plt.plot(xAxis, self.loss)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Loss Per Iteration')
        plt.show()

'''
# X inputs for network 1
X = [[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
    [0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0]]
for i in range(8):
    X[i].append(X[i][0]*X[i][1])
    X[i].append(X[i][0]*X[i][2])
    X[i].append(X[i][1]*X[i][2])
    X[i].append(X[i][0]*X[i][1]*X[i][2]) 
X = np.array(X)'''

# X inputs for network 2
X = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
              [0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0]])

# Y outputs, both networks
Y = np.array([[1], [1], [1], [1],
              [0], [0], [0], [0]])

(X, Y), (XT, YT) = mnist.load_data()
X = X.reshape(60000, 28*28)
Y = X.reshape(60000, 28*28)

nn = NeuralNetwork([28*28, 15, 28*28], alpha=50)

# train and test network
nn.fit(X, Y, epochs=100, displayUpdate=1)
'''
for i in range(len(X)):
    res = nn.predict(X[i])
    if res > 0.5:
        res = 1
    else:
        res = 0
    print(i, res)'''

pX = X.reshape(60000, 28, 28)
res = nn.predict(X[0])
pRes = res.reshape(28, 28)
plt.imshow(pX[0])
plt.imshow(pRes)
plt.show()

nn.print_info()
nn.show_learning()

# help from https://pyimagesearch.com/2021/05/06/backpropagation-from-scratch-with-python/

