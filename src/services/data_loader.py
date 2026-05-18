import gzip
import pickle

import numpy as np

from pathlib import Path


class MnistDataLoader:
    """
    Loads and prepares the MNIST dataset for the neural network.

    The loader reads the original `mnist.pkl.gz` file and converts
    the data into the format expected by the network implementation.
    """

    def __init__(self, data_path: str | Path, input_shape, output_classes):
        self.data_path = Path(data_path)
        self.input_shape = input_shape
        self.output_classes = output_classes

    def load_data(self):
        """
        Load raw MNIST data from the compressed pickle file.

        Returns:
            tuple: A tuple containing training data, validation data,
            and test data in the original MNIST pickle format.
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"MNIST data file not found: {self.data_path}")

        with gzip.open(self.data_path, "rb") as file:
            training_data, validation_data, test_data = pickle.load(
                file, encoding="latin1"
            )

        return training_data, validation_data, test_data

    def load_data_wrapper(self):
        """
        Load and convert MNIST data to the format expected by the network.

        Returns:
            tuple: A tuple containing training_data, validation_data,
            and test_data.

            training_data:
                List of tuples (x, y), where x has shape self.input_shape
                and y is a one-hot vector with shape (output_classes, 1).

            validation_data and test_data:
                Lists of tuples (x, y), where x has shape self.input_shape
                and y is an integer label from 0 to 9.
        """
        training_raw, validation_raw, test_raw = self.load_data()

        training_inputs = [np.reshape(x, self.input_shape) for x in training_raw[0]]

        training_results = [self.vectorized_result(y) for y in training_raw[1]]

        training_data = list(zip(training_inputs, training_results))

        validation_inputs = [np.reshape(x, self.input_shape) for x in validation_raw[0]]

        validation_data = list(zip(validation_inputs, validation_raw[1]))

        test_inputs = [np.reshape(x, self.input_shape) for x in test_raw[0]]

        test_data = list(zip(test_inputs, test_raw[1]))

        return training_data, validation_data, test_data

    def vectorized_result(self, label: int):
        """
        Convert a digit label into a one-hot vector.

        Example:
            3 -> [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]

        Args:
            label: Digit from 0 to 9.

        Returns:
            numpy.ndarray: A one-hot column vector with shape (10, 1).
        """
        result = np.zeros((self.output_classes, 1))
        result[label] = 1.0
        return result
