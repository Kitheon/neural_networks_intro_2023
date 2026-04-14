# from https://towardsdatascience.com/first-neural-network-for-beginners-explained-with-code-4cfd37e06eaf

import numpy, random, os
learningRate = 1
bias = 1
# make 3 weights in total for 2 neurons and the bias
weights = [random.random() for i in range(8)]

# learning step
def Perceptron(X1, X2, X3, output):
    outputP = (X1*weights[0] + X2*weights[1] + X3*weights[2] + X1*X2*weights[3] +
               X1*X3*weights[4] + X2*X3*weights[5] + X1*X2*X3*weights[6] + bias*weights[7])

    # sigmoid activation function
    if outputP > 0:
        outputP = 1
    else:
        outputP = 0
        
    error = output - outputP
    weights[0] += error * X1 * learningRate
    weights[1] += error * X2 * learningRate
    weights[2] += error * X3 * learningRate
    weights[3] += error * X1*X2 * learningRate
    weights[4] += error * X1*X3 * learningRate
    weights[5] += error * X2*X3 * learningRate
    weights[6] += error * X1*X2*X3 * learningRate
    weights[7] += error * bias * learningRate
    
# training process
for i in range(50):
    Perceptron(1, 1, 1, 1)
    Perceptron(1, 0, 0, 1)
    Perceptron(0, 1, 0, 1)
    Perceptron(0, 0, 1, 1)
    Perceptron(0, 0, 0, 0)
    Perceptron(1, 0, 1, 0)
    Perceptron(0, 1, 1, 0)
    Perceptron(1, 1, 0, 0)

# print results
for i in range(8):
    print(weights[i])

# test
X1 = int(input("Enter X1: "))
X2 = int(input("Enter X2: "))
X3 = int(input("Enter X3: "))
outputP = (X1*weights[0] + X2*weights[1] + X3*weights[2] + X1*X2*weights[3] +
               X1*X3*weights[4] + X2*X3*weights[5] + X1*X2*X3*weights[6] + bias*weights[7])
if outputP > 0:
    outputP = 1
else:
    outputP = 0
print("Result: ", outputP)











