import numpy as np
import pandas as pd
import json

def load_model_parameters(filepath):
    with open(filepath) as f:
        model_parameters = json.load(f)
        w = np.array(model_parameters["w"])
        b = model_parameters["b"]
        mu = np.array(model_parameters["mu"])
        sigma = np.array(model_parameters["sigma"])
        return w, b, mu, sigma

def feature_rescale(x,mu,sigma):
    return (x - mu) / sigma

def predict(x,w,b):
    z = np.dot(x,w) + b
    sigmoid = 1 / (1 + (np.e ** (-z)))
    return sigmoid

def accuray_report(w,b,mu,sigma,threshold=0.5):
    from sklearn.metrics import classification_report
    data = pd.read_csv("test_dataset.csv")
    x = data.drop("HeartDisease",axis=1)
    y = data["HeartDisease"]
    x = feature_rescale(x,mu,sigma)
    Y = (predict(x,w,b) >= threshold).astype("int")
    print(classification_report(y, Y))

dataset_features = [('Age',''),('Sex','M, F'),('ChestPainType','ASY, ATA, NAP, TA'),('RestingBP',''),('Cholesterol',''),
                    ('FastingBS',''),('RestingECG','LVH, Normal, ST'),('MaxHR',''),('ExerciseAngina','Y,N'),
                    ('Oldpeak',''),('ST_Slope','Down, Flat, Up')]

processed_dataset_features = ['Age','RestingBP','Cholesterol','FastingBS','MaxHR','Oldpeak','Sex_F','Sex_M',
                              'ChestPainType_ASY','ChestPainType_ATA','ChestPainType_NAP','ChestPainType_TA',
                              'RestingECG_LVH','RestingECG_NORMAL','RestingECG_ST','ExerciseAngina_N',
                              'ExerciseAngina_Y','ST_Slope_DOWN','ST_Slope_FLAT','ST_Slope_UP']

user_input_features = []
x = np.zeros(len(processed_dataset_features))
filepath = "model_parameter.json"
for feature,options in dataset_features:
    user_input_features.append(input(f"Enter {feature} {f"(Availabe Options are {options} )" if options else ""}:- ").upper())

for user_input,(feature,options) in zip(user_input_features,dataset_features):
    if options:
        index = processed_dataset_features.index("_".join((feature,user_input)))
        x[index] = 1
    else:
        index = processed_dataset_features.index(feature)
        x[index] = user_input
w, b, mu, sigma = load_model_parameters(filepath)
x = feature_rescale(x,mu,sigma)
chances = predict(x,w,b) * 100
print(f"Chances of Heart Disease is {chances}")