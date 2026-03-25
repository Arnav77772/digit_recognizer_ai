import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np

# 1. Dataset load
mnist = keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. Normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# 3. Model (Neural Network)
model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28,28)),   # 28x28 → 784
    keras.layers.Dense(128, activation='relu'),  # hidden layer
    keras.layers.Dense(10, activation='softmax') # output layer
])

# 4. Compile
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 5. Train
model.fit(x_train, y_train, epochs=5)

# 6. Test
loss, acc = model.evaluate(x_test, y_test)
print("Accuracy:", acc)

# 7. Prediction
prediction = model.predict(x_test)

# 8. Ek example dekhte hain
plt.imshow(x_test[0], cmap='gray')
plt.title(f"Actual: {y_test[0]} | Predicted: {np.argmax(prediction[0])}")
plt.axis('off')
plt.show()
