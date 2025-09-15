import torch

'''
#Introduction
In this file, i will try to explain and apply tensors with pytorch.
Tensors: Tensors are a specialized Data Structure similar to matrix and arrays, 
but with a N-Dimensional(Array is one dimension and a matrix is 2 dimensional.
'''

'''
#Creates a tensor from previous data
data = [[1,2], [3,4]]
x_data = torch.tensor(data)
print(x_data)
'''
#There is also a method to import from numpy, but i will not put in here.
'''
#Creates from another tensor
x_ones = torch.ones_like(x_data) #Retains the proprieties from x_data, but with Ones.
x_rand = torch.rand_like(x_data) #Overrides the datatype from x_data.
'''

'''
#Creating tensors with a shape.
shape = (2,3,) #This is a tuple os values.
#Creates a tensor with the shape.
rand_tensor = torch.rand(shape) #Randon values
ones_tensor = torch.ones(shape) #Fill with 1
zeros_tensor = torch.ones(shape) #Fill with 0
print(f"Random Tensor: \n {rand_tensor} \n")
print(f"Ones Tensor: \n {ones_tensor} \n")
print(f"Zeros Tensor: \n {zeros_tensor}")
'''
'''
#Attributes of a tensor.
tensor = torch.rand(3,4)
print(f"Shape of tensor: {tensor.shape}") #torch.Size([3,4])
print(f"Datatype of tensor: {tensor.dtype}") #torch.float32
print(f"Device tensor is stored on: {tensor.device}") #cpu
'''

#Operations on tensors

#Tensor data retrieve
tensor = torch.ones(4, 4) #Create a 4x4 tensor full of one.
print(f"First row: {tensor[0]}") #Print the first row of the tensor
print(f"First column: {tensor[:, 0]}") #Print the first column of the tensor
print(f"Last column: {tensor[..., -1]}") #Print the last column of the tensor
print(tensor)
tensor[:,1] = 0 #Make all the entries in the second column = 0
print(tensor)

t1 = torch.cat([tensor, tensor, tensor], dim=1) # Unify the tensors in a given dimension
print(t1)

#Arithmetic Operations
# This computes the matrix multiplication between two tensors. y1, y2, y3 will have the same value
# ``tensor.T`` returns the transpose of a tensor
y1 = tensor @ tensor.T # @ = Matrix multiplication
y2 = tensor.matmul(tensor.T)

y3 = torch.rand_like(y1)
torch.matmul(tensor, tensor.T, out=y3)


# This computes the element-wise product. z1, z2, z3 will have the same value
z1 = tensor * tensor
z2 = tensor.mul(tensor)

z3 = torch.rand_like(tensor)
torch.mul(tensor, tensor, out=z3)
