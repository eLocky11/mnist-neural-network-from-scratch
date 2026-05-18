import random
import time

import numpy as np


class Network:
    """
    Simple feedforward neural network implementation based on
    Michael Nielsen's educational neural network example.

    This implementation uses NumPy and manually implements:
    - feedforward;
    - stochastic gradient descent;
    - backpropagation.

    It is designed for learning purposes, not for production use.
    """

    def __init__(self, sizes: list[int]):
        self.num_layers = len(sizes)
        self.sizes = sizes

        self.biases = [
            np.random.randn(y, 1)
            for y in sizes[1:]
        ]

        self.weights = [
            np.random.randn(y, x)
            for x, y in zip(sizes[:-1], sizes[1:])
        ]

    def feedforward(self, activation):
        for bias, weight in zip(self.biases, self.weights):
            activation = sigmoid(np.dot(weight, activation) + bias)

        return activation

    def SGD(self, training_data, epochs, mini_batch_size, eta, test_data=None):
        if test_data is not None:
            test_data_count = len(test_data)

        training_data_count = len(training_data)

        for epoch in range(epochs):
            start_time = time.time()

            random.shuffle(training_data)

            mini_batches = [
                training_data[k:k + mini_batch_size]
                for k in range(0, training_data_count, mini_batch_size)
            ]

            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch, eta)

            end_time = time.time()

            if test_data is not None:
                print(
                    "Epoch {0}: {1} / {2}, took {3:.2f} seconds".format(
                        epoch,
                        self.evaluate(test_data),
                        test_data_count,
                        end_time - start_time
                    )
                )
            else:
                print(
                    "Epoch {0} complete in {1:.2f} seconds".format(
                        epoch,
                        end_time - start_time
                    )
                )

    def update_mini_batch(self, mini_batch, eta):
        nabla_b = [
            np.zeros(bias.shape)
            for bias in self.biases
        ]

        nabla_w = [
            np.zeros(weight.shape)
            for weight in self.weights
        ]

        for x, y in mini_batch:
            delta_nabla_b, delta_nabla_w = self.backprop(x, y)

            nabla_b = [
                nb + dnb
                for nb, dnb in zip(nabla_b, delta_nabla_b)
            ]

            nabla_w = [
                nw + dnw
                for nw, dnw in zip(nabla_w, delta_nabla_w)
            ]

        self.weights = [
            weight - (eta / len(mini_batch)) * nw
            for weight, nw in zip(self.weights, nabla_w)
        ]

        self.biases = [
            bias - (eta / len(mini_batch)) * nb
            for bias, nb in zip(self.biases, nabla_b)
        ]

    def backprop(self, x, y):
        nabla_b = [
            np.zeros(bias.shape)
            for bias in self.biases
        ]

        nabla_w = [
            np.zeros(weight.shape)
            for weight in self.weights
        ]

        activation = x
        activations = [x]
        zs = []

        for bias, weight in zip(self.biases, self.weights):
            z = np.dot(weight, activation) + bias
            zs.append(z)

            activation = sigmoid(z)
            activations.append(activation)

        delta = self.cost_derivative(
            activations[-1],
            y
        ) * sigmoid_prime(zs[-1])

        nabla_b[-1] = delta
        nabla_w[-1] = np.dot(
            delta,
            activations[-2].transpose()
        )

        for layer_index in range(2, self.num_layers):
            z = zs[-layer_index]
            sigmoid_derivative = sigmoid_prime(z)

            delta = np.dot(
                self.weights[-layer_index + 1].transpose(),
                delta
            ) * sigmoid_derivative

            nabla_b[-layer_index] = delta
            nabla_w[-layer_index] = np.dot(
                delta,
                activations[-layer_index - 1].transpose()
            )

        return nabla_b, nabla_w

    def evaluate(self, test_data):
        test_results = [
            (np.argmax(self.feedforward(x)), y)
            for x, y in test_data
        ]

        return sum(
            int(predicted_digit == expected_digit)
            for predicted_digit, expected_digit in test_results
        )

    def cost_derivative(self, output_activations, y):
        return output_activations - y


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(z):
    return sigmoid(z) * (1 - sigmoid(z))