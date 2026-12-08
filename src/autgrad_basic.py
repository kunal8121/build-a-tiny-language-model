import torch

w = torch.tensor(2.0, requires_grad=True)

target = torch.tensor(10)

prediction = w * 3

loss = (prediction - target) ** 2

loss.backward()

print("Prediction:", prediction.item())
print("Loss:", loss.item())
print("Gradient:", w.grad.item())


# y = x ** 2
#
# y.backward()
#
# print(x.grad)
#
# print("x:", x)
# print("y:", y)
# print("Gradient:", x.grad)