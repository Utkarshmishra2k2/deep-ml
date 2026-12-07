import numpy as np


def digit_network_forward(image, weights, biases):
    """Run an image through a fully connected sigmoid network.

    Returns (output activations rounded to 4 decimals, predicted digit).
    """
    # Flatten the 2D image row by row into a 1D input vector
    a = np.asarray(image, dtype=float).flatten()

    # Propagate through each layer
    for W, b in zip(weights, biases):
        z = np.dot(W, a) + b
        a = 1.0 / (1.0 + np.exp(-z))

    # Find the index of the highest activation (argmax picks the first on ties)
    predicted_digit = int(np.argmax(a))

    # Convert to standard Python floats rounded to 4 decimal places
    output_activations = [round(float(val), 4) for val in a]

    return output_activations, predicted_digit
