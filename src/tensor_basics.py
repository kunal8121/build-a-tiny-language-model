import torch

# #1. Scalar: A Single number
# scalar = torch.tensor(10)
#
# #2. Vector: A collection of numbers
# vector = torch.tensor([10, 20, 30])
#
#
# #3. Matrix: A collection of rows and columns
# matrix = torch.tensor([
#     [1, 2, 3],
#     [4, 5, 6]
# ])
#
#
# #4. 3D Tensor
# tensor_3d = torch.tensor([
#     [[1, 2], [3, 4]],
#     [[5, 6], [7, 8]]
# ])
#
# print("Scalar:", scalar)
# print("Vector:", vector)
# print("Matrix:\n", matrix)
# print("3D Tensor:\n", tensor_3d)
#
# print("\n--- Shapes ---")
# print("Scalar shape:", scalar.shape)
# print("Vector shape:", vector.shape)
# print("Matrix shape:", matrix.shape)
# print("3D Tensor shape:", tensor_3d.shape)
#
# print("\n--- Dimensions ---")
# print("Scalar dimensions:", scalar.ndim)
# print("Vector dimensions:", vector.ndim)
# print("Matrix dimensions:", matrix.ndim)
# print("3D Tensor dimensions:", tensor_3d.ndim)



a = torch.tensor([1, 2, 3])
b = torch.tensor([10, 20, 30])

# Element-wise addition
print("Addition:", a + b)

# Element-wise multiplication
print("Multiplication:", a * b)

# Scalar multiplication
print("Scalar multiplication:", a * 2)

# Matrix multiplication
x = torch.tensor([
    [1, 2],
    [3, 4]
])

y = torch.tensor([
    [5, 6],
    [7, 8]
])

print("Matrix multiplication:\n", torch.matmul(x, y))

