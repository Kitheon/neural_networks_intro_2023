# help from https://pyimagesearch.com/2021/05/06/backpropagation-from-scratch-with-python/
import numpy as np
import random

class NeuralNetwork:
    def __init__(self, layers, alpha=0.1):
        # initialize weights, network architecture, and learning rate
        self.weights = []
        self.bias = []
        self.layers = layers
        self.alpha = alpha
        '''
        # weights in first layer get a random value
        for i in range(layers[1]):
            ws = []
            for j in range(layers[0]):
                w = random.random()*2 - 1
                ws.append(w)
            self.weights.append(ws)'''
        # weights for hidden layers
        for i in range(0, len(layers)-1):
            for ii in range(layers[i+1]):
                ws = []
                for iii in range(layers[i]):
                    w = random.random()*2-1
                    ws.append(w)
                self.weights.append(ws)
        # random weights for output bias
        for i in range(layers[-1]):
            b = random.random()*2 - 1
            self.bias.append(b)

    # debugging function
    def __repr__(self):
        # return a string that rerpresents the network
        print(self.weights)
        return "Neural Network: {}".format("-".join(str(l) for l in self.layers))

    # define sigmoid function
    def sigmoid(self, x):
        return 1.0 / (1 + np.exp(-x))

    # define derivative of sigmoid function
    def sigmoid_deriv(self, x):
        return x * (1-x)

    # train the neural network
    def fit(self, X, Y, epochs=1000, displayUpdate=100):
        # loop over the desired number of epochs
        for epoch in range(epochs):
            # loop over each data point and train
            for (x, target) in zip(X, Y):
                self.fit_partial(x, target)

            # display an update every dU epochs
            if epoch == 0 or (epoch + 1) % displayUpdate == 0:
                loss = self.calculate_loss(X, Y)
                print("[INFO] epoch={}, loss={:.7f}".format(
                    epoch + 1, loss))

    # construct a list of output activations for each layer
    def fit_partial(self, X, Y):
        A = [np.atleast_2d(X)]

        # Forward propagation
        for layer in range(len(self.weights)):
            # feedforward activation on current layer to get net input
            print("A", A)
            print("W", self.weights[layer])
            netInput = A[layer].dot(self.weights[layer])

            # get net output by applying sigmoid function on net input
            netOutput = self.sigmoid(netInput)
            
            # add the net output to the list of activations
            A.append(netOutput)

        # Backward propagation
        # first comput difference between prediction and true target value
        error = A[-1] - Y

        # now apply chain rule
        D = [error * self.sigmoid_deriv(A[-1])]
        for layer in np.arange(len(A) - 2, 0, -1):
            delta = D[-1].dot(self.weights[layer].T)
            delta = delta * self.sigmoid_deriv(A[layer])
            D.append(delta)

        # reverse deltas because we looped in reverse order
        D = D[::-1]

        # Weight Update
        for layer in np.arange(0, len(self.weights)):
            self.weights[layer] += -self.alpha * A[layer].T.dot(D[layer])

    # predict a value given x inputs
    def predict(self, X, addBias=True):
        # initialize output prediction as the input features
        p = np.atleast_2d(X)

        # loop over all layers in network
        for layer in np.arange(0, len(self.weights)):
            p = self.sigmoid(np.dot(p, self.weights[layer]))

        return p

    # make predictions for the input data to compute the loss
    def calculate_loss(self, X, targets):
        targets = np.atleast_2d(targets)
        predictions = self.predict(X, addBias=False)
        loss = 0.5 * np.sum((predictions - targets) ** 2)

        return loss

X = [[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
    [0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0]]
for i in range(8):
    X[i].append(X[i][0]*X[i][1])
    X[i].append(X[i][0]*X[i][2])
    X[i].append(X[i][1]*X[i][2])
    X[i].append(X[i][0]*X[i][1]*X[i][2]) 
X = np.array(X)

X = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
            [0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0]])
Y = np.array([[1], [1], [1], [1],
              [0], [0], [0], [0]])
nn = NeuralNetwork([3, 3, 1], alpha=0.5)
print(nn)
nn.fit(X, Y, epochs=1000, displayUpdate=100)
for i in range(len(X)):
    print(i, nn.predict(X[i]))













