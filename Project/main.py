import numpy as np
import pandas as pd
import keras
import matplotlib as plt

C = 112
sample = 128
T = 128
F1 = 8
F2 = 16
D=2
N=3

userA = pd.read_csv("DataSets/HandsMovement/user_a.csv")
userB = pd.read_csv("DataSets/HandsMovement/user_b.csv")
userC = pd.read_csv("DataSets/HandsMovement/user_c.csv")
userD = pd.read_csv("DataSets/HandsMovement/user_d.csv")
df = pd.concat([userA, userB, userC, userD])

print(userA.describe())

model = keras.Sequential()

# Input
print("input")
#model.add(keras.layers.Input(output=(C, T)))
model.add(keras.layers.Reshape(input_shape=(C, T), target_shape=(C, T, 1)))

# 2D convolution
print("2d")
model.add(keras.layers.Conv2D(F1, kernel_size=(1, sample//2), activation="linear"))
model.add(keras.layers.BatchNormalization())

print("d2d")
model.add(keras.layers.DepthwiseConv2D(depth_multiplier=D*F1, kernel_size=(C, 1), use_bias=False, activation="linear"))
print("after")
model.add(keras.layers.BatchNormalization())
model.add(keras.layers.Activation(activation='elu'))
model.add(keras.layers.AveragePooling2D(pool_size=(1, 4)))
model.add(keras.layers.Dropout(0.5))

print("s2d")
model.add(keras.layers.SeparableConv2D(F2, kernel_size=(1, 16), use_bias=False, padding='same', activation="linear"))
model.add(keras.layers.BatchNormalization())
model.add(keras.layers.Activation(activation='elu'))
model.add(keras.layers.AveragePooling2D(pool_size=(1, 8)))
model.add(keras.layers.Dropout(0.5))

print("out")
model.add(keras.layers.Flatten())
model.add(keras.layers.Dense(N, activation='softmax'))

X = df.iloc[:, 1:]
print(X.shape)
Y = df.iloc[:, 0]
print(Y.shape)

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

print("ABC")
model.summary()
model.fit(X, Y, epochs=10)