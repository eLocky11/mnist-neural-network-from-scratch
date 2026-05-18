from src.networks.network1 import Network
from src.services.data_loader import MnistDataLoader


DATA_PATH = "src/data/mnist.pkl.gz"

INPUT_SHAPE = (784, 1)
INPUT_SIZE = INPUT_SHAPE[0]

HIDDEN_SIZE = 30
OUTPUT_CLASSES = 10

EPOCHS = 30
MINI_BATCH_SIZE = 10
LEARNING_RATE = 3.0


def main():
    loader = MnistDataLoader(
        data_path=DATA_PATH,
        input_shape=INPUT_SHAPE,
        output_classes=OUTPUT_CLASSES
    )

    training_data, validation_data, test_data = loader.load_data_wrapper()

    network = Network([
        INPUT_SIZE,
        HIDDEN_SIZE,
        OUTPUT_CLASSES
    ])

    network.SGD(
        training_data=training_data,
        epochs=EPOCHS,
        mini_batch_size=MINI_BATCH_SIZE,
        eta=LEARNING_RATE,
        test_data=test_data
    )


if __name__ == "__main__":
    main()