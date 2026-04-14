# Example input values for a mini-batch
input_values = [-2, 0, 1, 3, 5]

mean = sum(input_values) / len(input_values)
variance = sum((x - mean)**2 for x in input_values) / len(input_values)

normalized_values = [(x - mean) / (variance**0.5) for x in input_values]
print(normalized_values)

mean_batch = sum(input_values) / len(input_values)
variance_batch = sum((x - mean_batch)**2 for x in input_values) / len(input_values)
normalized_values_batch = [(x - mean_batch) / (variance_batch**0.5) for x in input_values]

gamma = 2  # Example scaling parameter (learnable)
beta = 1   # Example shifting parameter (learnable)
scaled_shifted_values = [gamma * x + beta for x in normalized_values_batch]

print(scaled_shifted_values)