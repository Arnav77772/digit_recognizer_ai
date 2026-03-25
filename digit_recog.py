import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
mnist = keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train / 255.0
x_test = x_test / 255.0
model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28,28)),   # 28x28 → 784
    keras.layers.Dense(128, activation='relu'),  # hidden layer
    keras.layers.Dense(10, activation='softmax') # output layer
])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5)
loss, acc = model.evaluate(x_test, y_test)
print("Accuracy:", acc)
prediction = model.predict(x_test)
plt.imshow(x_test[0], cmap='gray')
plt.title(f"Actual: {y_test[0]} | Predicted: {np.argmax(prediction[0])}")
plt.axis('off')
