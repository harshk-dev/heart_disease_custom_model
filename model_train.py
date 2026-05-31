import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

def fw_b(X,w,b):
    z = np.dot(X,w) + b
    sigmod_y = 1 / (1 + (np.e ** (-z)))
    return np.clip(sigmod_y,1e-15,1-1e-15)

def compute_cost(x,y,fx):
    m = x.shape[0]
    loss_function = (-y)*(np.log(fx)) - (1-y)*(np.log(1-fx))
    total_cost = (1/m)*loss_function.sum()
    return  total_cost

def compute_gradient(x,y,fx):
    m = x.shape[0]
    dj_dw = (1/m)*np.linalg.matmul(fx-y,x)
    dj_db = (1/m)*(fx-y).sum()
    return dj_dw, dj_db

def gradient_decent(X,y,w,b,alpha,iterations):
    j_history = []
    j_num = 0
    for i in range(iterations):
        j_num += 1
        fx = fw_b(X,w,b)
        if j_num == 10:
            print(f"{i+1}th Cycle")
            j_history.append(compute_cost(X,y,fx))
            j_num = 0
        dj_dw, dj_db = compute_gradient(X,y,fx)
        w = w - (alpha * dj_dw)
        b = b - (alpha * dj_db)
    return w,b,j_history

def vectorize_data(data):
    string_coloumns = data.select_dtypes(include="object").columns
    data_vectorize = pd.get_dummies(data,columns=string_coloumns)
    bool_columns = data_vectorize.select_dtypes(include="bool").columns
    data_vectorize[bool_columns] = data_vectorize[bool_columns].astype("int")
    return data_vectorize

def feature_rescale(data):
    mu = np.mean(data,axis=0)
    sigma = np.std(data,axis=0)
    return (data - mu)/sigma, mu, sigma

def save_parameters(file_path,w,b,mu,sigma):
    model_parameters = {
        "w" : w.tolist(),
        "b" : b,
        "mu" : mu.tolist(),
        "sigma" : sigma.tolist()
    }
    with open(file_path,"w") as f:
        json.dump(model_parameters,f,indent=4)

def load_parameters(file_path):
    with open(file_path) as f:
        model_parameters = json.load(f)
    return model_parameters["w"], model_parameters["b"]


data = pd.read_csv("dataset.csv")
parameters_file_path = "model_parameter.json"
X, mu, sigma = feature_rescale(vectorize_data(data.drop("HeartDisease",axis=1)))
y = data["HeartDisease"]
X = X.to_numpy()
y = y.to_numpy()
try:
    w,b = load_parameters(parameters_file_path)
except Exception as e:
    w = np.zeros(X.shape[1])
    b = 0
    print(e)
del data
w,b,j_history = gradient_decent(X,y,w,b,alpha=0.5,iterations=100000)
print(f"w = {w}\nb = {b}")
save_parameters(parameters_file_path,w,b,mu,sigma)
plt.plot(j_history)
plt.show()