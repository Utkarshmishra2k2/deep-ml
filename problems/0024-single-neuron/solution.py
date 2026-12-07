import math

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    # Your code here
    probabilities = []
    
    for feature_vector in features:
        z = sum(w * x for w, x in zip(weights, feature_vector)) + bias
        prob = 1 / (1 + math.exp(-z))
        probabilities.append(prob)
        
    mse = sum((p - y) ** 2 for p, y in zip(probabilities, labels)) / len(labels)
    
    probabilities = [round(p, 4) for p in probabilities]
    mse = round(mse, 4)
    
    return probabilities, mse