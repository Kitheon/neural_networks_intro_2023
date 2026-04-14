import numpy as np
import math
from keras.datasets import mnist
from numpy.ma.core import ceil
from scipy.spatial import distance
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# load data
(train_x, train_y), (test_x, test_y) = mnist.load_data()
train_x = np.reshape(train_x, [60000, 28*28])
test_x = np.reshape(test_x, [10000, 28*28])
print(train_x.shape, test_x.shape, train_y.shape, test_y.shape)

# HELPER FUNCTIONS
# normalize data
def minmax_scaler(data):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)
    return scaled

# euclidean distance
def e_distance(x, y):
    return distance.euclidean(x, y)

# manhattan distance
def m_distance(x, y):
    return distance.cityblock(x, y)

# best matching unit search
def winning_neuron(data, t, som, num_rows, num_cols):
    winner = [0, 0]
    shortest_distance = np.sqrt(data.shape[1])
    input_data = data[t]
    for row in range(num_rows):
        for col in range(num_cols):
            distance = e_distance(som[row][col], data[t])
            if distance < shortest_distance:
                shortest_distance = distance
                winner = [row, col]
    return winner

# learning rate and neighborhood range calculation
def decay(step, max_steps, max_learning_rate, max_m_distance):
    coefficient = 1.0 - (np.float64(step)/max_steps)
    learning_rate = max_learning_rate * math.exp(-step / (0.25*max_steps))
    neighborhood_range = ceil(max_m_distance * math.exp(-step / (0.25*max_steps)))

    return learning_rate, neighborhood_range

# parameters
num_rows = 1
num_cols = 40
max_m_distance = 31
max_learning_rate = 0.5
max_steps = int(7.5*10e3)


# TRAINING
train_x_norm = minmax_scaler(train_x)   # normalization

# initializing SOM
num_dims = train_x_norm.shape[1]
np.random.seed(40)
som = np.random.random_sample(size=(num_rows, num_cols, num_dims))


# start training iterations
for step in range(max_steps):
    learning_rate, neighborhood_range = decay(step, max_steps, max_learning_rate, max_m_distance)
    if (step+1) % 1000 == 0 or step == 0:
        print("Iteration: ", step+1, "LR", learning_rate, "NR", neighborhood_range)
    
    t = np.random.randint(0, high=train_x_norm.shape[0])
    winner = winning_neuron(train_x_norm, t, som, num_rows, num_cols)
    for row in range(num_rows):
        for col in range(num_cols):
            if m_distance([row, col], winner) <= neighborhood_range:
                som[row][col] += learning_rate * (train_x_norm[t] - som[row][col]) # update neighbor's weight
print("Training Complete")

print(som.shape)
som = np.reshape(som, [num_cols, 28, 28])
fig, axs = plt.subplots(5, 8)
for row in range(5):
    for col in range(8):
        axs[row, col].imshow(som[row*8 + col], cmap = 'gray')
        axs[row, col].axis("off")
plt.subplots_adjust(wspace=0, hspace=0)
plt.show()

# help from https://towardsdatascience.com/understanding-self-organising-map-neural-network-with-python-code-7a77f501e985