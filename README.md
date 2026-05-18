# Neural Networks and Deep Learning - MNIST Prototype

## Overview

This is a learning project created while studying deep learning with the book **Neural Networks and Deep Learning** by **Michael Nielsen**.

The project is based on the educational neural network implementation from the book and is used to understand how a simple feedforward neural network works internally.

The current version implements the first basic neural network model for recognizing handwritten digits from the MNIST dataset.

The project is intended for learning purposes only.

---

## Current Status

Implemented:

- MNIST data loading from `mnist.pkl.gz`
- Data preparation for the neural network
- Feedforward neural network
- Mini-batch stochastic gradient descent
- Backpropagation
- Evaluation on the MNIST test dataset

Currently implemented model:

```text
Model 1: Basic feedforward neural network
```

Planned future work:

```text
Model 2: Improved neural network version from the book
Model 3: Final / more advanced model from the book
```

---

## Project Structure

```text
app.py
src/
├── data/
│   └── mnist.pkl.gz
├── networks/
│   └── network1.py
└── services/
    └── data_loader.py
```

### `app.py`

Main entry point of the project.

It defines experiment parameters, loads the dataset, creates the neural network, and starts training.

### `src/services/data_loader.py`

Loads and prepares the MNIST dataset.

It converts the original dataset format into the format expected by the neural network implementation.

### `src/networks/network1.py`

Contains the first neural network implementation.

This model manually implements:

- feedforward;
- mini-batch stochastic gradient descent;
- backpropagation;
- evaluation.

---

## Dataset

The project uses the MNIST handwritten digit dataset stored as:

```text
mnist.pkl.gz
```

The input images are 28×28 pixels and are reshaped into column vectors:

```text
784 × 1
```

The network output contains 10 neurons, one for each digit:

```text
0, 1, 2, 3, 4, 5, 6, 7, 8, 9
```

---

## How to Run

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the project from the repository root:

```bash
python app.py
```

Example output:

```text
Epoch 0: 9158 / 10000, took 6.88 seconds
Epoch 1: 9226 / 10000, took 7.74 seconds
...
```

The numbers show how many test images were classified correctly out of 10,000.

---

## Learning Goals

The main goal of this project is to understand the internal mechanics of a neural network without relying on high-level deep learning frameworks.

The project focuses on:

- how data is prepared for a neural network;
- how weights and biases are initialized;
- how feedforward calculation works;
- how the cost derivative is used;
- how backpropagation updates gradients;
- how mini-batch stochastic gradient descent trains the model.

---

## Roadmap

Planned improvements:

- Add clearer training logs
- Add validation dataset usage
- Add model accuracy percentage output
- Add simple prediction examples
- Add comments explaining the math step by step
- Implement the next neural network versions from the book
- Compare results between different model versions

---

## Credits

This project is based on the educational code and explanations from:

**Neural Networks and Deep Learning**  
by **Michael Nielsen**

Original book and code:

```text
http://neuralnetworksanddeeplearning.com/
```

The code in this repository is adapted and reorganized for personal learning and practice.

---

## License

This project is based on code originally released under the MIT License by Michael Nielsen.

The original copyright notice and MIT License text should be preserved in the repository.

See the `LICENSE.txt` file for details.
