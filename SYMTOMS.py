symptoms = ['fever', 'cough', 'headache', 'fatigue'] 
symptoms 
encoded_symptoms = [1, 1, 0, 1]  # 1 = present, 0 = absent 
encoded_symptoms 
models = ['Naive Bayes', 'Decision Tree', 'Random Forest'] 
accuracy = [0.82, 0.85, 0.90] 
accuracy 
diseases = ['Flu', 'COVID-19', 'Migraine'] 
probability = [0.65, 0.25, 0.10] 
probability 
import matplotlib.pyplot as plt 
plt.bar(symptoms, encoded_symptoms) 
plt.xlabel("Symptoms") 
plt.ylabel("Presence (1 = Yes, 0 = No)") 
plt.title("User Symptom Input Overview\n(Data Collection Module)") 
plt.show() 
plt.bar(models, accuracy) 
plt.xlabel("Machine Learning Models") 
plt.ylabel("Accuracy") 
plt.title("Model Performance Comparison\n(Model Training Module)") 
34  
plt.show() 
plt.pie(probability, labels=diseases, autopct='%1.1f%%') 
plt.title("Predicted Disease Probability\n(Disease Prediction Module)") 
plt.show() 
plt.figure(figsize=(8, 5)) pos 
= nx.spring_layout(graph, 
seed=42)  
nx.draw(graph, pos, with_labels=True, node_size=500, node_color='lightblue', 
edge_color='gray')  
labels = nx.get_edge_attributes(graph, 'weight')  
nx.draw_networkx_edge_labels(graph, 
pos, 
edge_labels=labels) 
plt.title('Smart City Road Network') plt.show() import numpy as np 
import pandas as pd import matplotlib.pyplot as plt import seaborn as 
sns from sklearn.model_selection import train_test_split, KFold, 
cross_val_score, StratifiedKFold from sklearn.preprocessing import 
StandardScaler, 
MinMaxScaler, RobustScaler, LabelEncoder, 
OneHotEncoder  
from sklearn.impute import SimpleImputer, KNNImputer from 
sklearn.feature_selection import SelectKBest, f_classif, RFE from 
sklearn.ensemble 
import 
GradientBoostingClassifier 
from 
RandomForestClassifier, 
sklearn.linear_model 
import 
LogisticRegression, RidgeClassifier from sklearn.svm import SVC  
from sklearn.neighbors import KNeighborsClassifier  
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, 
roc_auc_score, roc_curve  
from imblearn.over_sampling import SMOTE, 
ADASYN from imblearn.under_sampling import 
TomekLinks, NearMiss from imblearn.combine 
import 
SMOTETomek 
sklearn.utils.class_weight 
from 
import 
compute_class_weight from scipy.stats import 
zscore  
35  
# 
Data 
and 
Cleaning 
Preprocessing 
Functions 
DataPreprocessor:     
__init__(self, df):         
df.copy()  
class 
def 
self.df = 
def handle_missing_values(self, strategy='mean'):  
imputer 
= KNNImputer(n_neighbors=5) if strategy == 'knn' else 
SimpleImputer(strategy=strategy)  
self.df.iloc[:, 
:] 
imputer.fit_transform(self.df)         
self         def remove_duplicates(self):  
self.df = self.df.drop_duplicates()         
self         
= 
return 
return 
def remove_outliers(self, method='zscore', 
threshold=3):         if method == 'zscore':  
z_scores 
np.abs(zscore(self.df.select_dtypes(include=[np.number])))             
self.df = self.df[(z_scores < threshold).all(axis=1)]         
== 'iqr':  
Q1 = self.df.quantile(0.25)  
Q3 
= 
self.df.quantile(0.75)             
IQR = Q3 - Q1  
= 
elif method 
self.df = self.df[~((self.df < (Q1 - 1.5 * IQR)) | (self.df > (Q3 + 1.5 * 
IQR))).any(axis=1)]  
return self         
scale_features(self, 
method='standard'):  
scalers = {  
def 
'standard': StandardScaler(),  
'minmax': MinMaxScaler(),  
'robust': RobustScaler()  
}  
scaler = scalers.get(method, StandardScaler())  
36  
numeric_cols 
= 
self.df.select_dtypes(include=[np.number]).columns         
self.df[numeric_cols] 
scaler.fit_transform(self.df[numeric_cols])         
= 
return self         
def 
if 
encode_categorical_data(self, encoding_type='label'):         
encoding_type == 'label':             
self.df.select_dtypes(include=['object']).columns:  
le = LabelEncoder()  
self.df[col] 
= 
le.fit_transform(self.df[col])         
encoding_type == 'onehot':  
self.df 
elif 
= pd.get_dummies(self.df, 
drop_first=True)         
return self         
def 
balance_dataset(self, method='smote'):  
X, y = self.df.drop(columns=['Target']), 
self.df['Target']         
if method == 'smote':             
sampler = SMOTE()         
sampler = ADASYN()         
'tomek':             
elif method == 'adasyn':             
elif method == 
sampler = TomekLinks()         
method == 'nearmiss':             
elif 
sampler = 
NearMiss()         
elif method == 'smote_tomek':             
sampler = SMOTETomek()
         else:  
return self  
for col in 
X_resampled, y_resampled = sampler.fit_resample(X, y)  
self.df = pd.concat([pd.DataFrame(X_resampled), pd.DataFrame(y_resampled, 
columns=['Target'])], axis=1)  
return self         
def 
get_preprocessed_data(se
lf):  
return self.df  
# Generate a synthetic dataset def 
generate_synthetic_dataset(samples
37  
np.random.seed(42)     
=5000):     
data = {  
'Feature1': np.random.rand(samples),  
'Feature2': np.random.rand(samples) * 50,  
'Feature3': np.random.randint(1, 100, samples),  
'Feature4': np.random.normal(10, 5, samples),  
'Feature5': np.random.choice(['A', 'B', 'C'], samples),  
'Feature6': np.random.randint(0, 2, samples),  
'Target': np.random.choice([0, 1], samples, p=[0.8, 0.2])  # Introduce imbalance  
}  
df 
pd.DataFrame(data)     
return df  
= 
# Load and preprocess 
dataset 
df 
= 
generate_synthetic_datas
et() 
preprocessor 
DataPreprocessor(df)  
= 
df_cleaned = (preprocessor.handle_missing_values('knn')  
.remove_duplicates()  
.remove_outliers('iqr')  
.scale_features('robust')  
.encode_categorical_data('onehot')  
.balance_dataset('smote_tomek')  
.get_preprocessed_data())  
# Split data into train and test 
sets 
X 
df_cleaned.drop(columns=['Target']) 
y 
df_cleaned['Target']  
= 
= 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, 
stratify=y)  
38  
# 
Adjust class weights for imbalanced learning class_weights = 
compute_class_weight('balanced', 
classes=np.unique(y_train), 
y=y_train) 
class_weights_dict = {i: class_weights[i] for i in range(len(class_weights))}  
# 
Train a model model = 
GradientBoostingClassifier() 
model.fit(X_train, y_train) # 
Predictions 
y_pred 
= 
model.predict(X_test) accuracy 
= 
accuracy_score(y_test, 
y_pred) 
print(f'Model 
Accuracy: {accuracy:.2f}')  
# 
ROC 
Curve 
y_prob 
= 
model.predict_proba(X_test)[:, 1] fpr, tpr, _ = 
roc_curve(y_test, 
y_prob) 
marker='.') 
plt.xlabel('False 
plt.plot(fpr, 
Positive 
tpr, 
Rate') 
plt.ylabel('True Positive Rate') plt.title('ROC 
Curve') 
plt.show() 
# 
Confusion 
Matrix 
conf_matrix = confusion_matrix(y_test, y_pred) 
sns.heatmap(conf_matrix, annot=True, fmt='d', 
cmap='Blues') 
plt.xlabel('Predicted 
plt.ylabel('True 
Label') 
Label') 
plt.title('Confusion 
Matrix') plt.show()  
# Feature Importance Plot  
feature_importances 
plt.figure(figsize=(8, 5))  
= 
model.feature_importances_ 
sns.barplot(x=feature_importances, 
palette='viridis') 
plt.xlabel('Feature 
y=X.columns, 
Importance') 
plt.ylabel('Feature') plt.title('Feature Importance in 
Model Prediction') plt.show() # Classification Report 
print('Classification 
Report:') 
print(classification_report(y_test, 
numpy as np  
y_pred)) 
import 
39  
  
40  
  
import pandas as pd import cv2 import nltk import matplotlib.pyplot 
as plt from sklearn.impute import SimpleImputer from 
sklearn.preprocessing import MinMaxScaler, StandardScaler, 
RobustScaler, OneHotEncoder, LabelEncoder from 
sklearn.decomposition import PCA from 
sklearn.feature_extraction.text import TfidfVectorizer from 
nltk.tokenize import word_tokenize from nltk.corpus import 
stopwords from nltk.stem import PorterStemmer, 
WordNetLemmatizer from statsmodels.tsa.seasonal import 
seasonal_decompose from scipy.stats import boxcox def 
preprocess_numerical_data():  
    print("\n---- NUMERICAL DATA PREPROCESSING ----\n")  
    df = pd.DataFrame({'A': [1, 2, np.nan, 4, 5], 'B': [10, np.nan, 30, 40, 50], 'C': [100, 
200, 300, 400, np.nan]})  
      
    print("Original Data:\n", df)  
      
    # Handling Missing Values  
    imputer = SimpleImputer(strategy='mean')  
    df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)     
print("\nImputed Data:\n", df_imputed)  
      
    # Scaling  
    scaler = MinMaxScaler()  
    df_scaled = pd.DataFrame(scaler.fit_transform(df_imputed), columns=df.columns)     
print("\nMin-Max Scaled Data:\n", df_scaled)  
      
    return df_scaled  
  
def preprocess_categorical_data():  
print("\n---- CATEGORICAL DATA PREPROCESSING ----\n")  
df = pd.DataFrame({'Category': ['Apple', 'Banana', 'Apple', 'Mango', 'Banana']})  
      
    print("Original Categorical Data:\n", df)  
# One-Hot Encoding  
encoder 
OneHotEncoder(sparse_output=False)     
one_hot_encoded 
encoder.fit_transform(df[['Category']])     
= 
= 
df_one_hot = pd.DataFrame(one_hot_encoded, 
columns=encoder.get_feature_names_out())     
print("\nOne-Hot Encoded Data:\n", df_one_hot)  
# 
Label Encoding     
label_encoder 
= 
LabelEncoder()  
df['Encoded'] = label_encoder.fit_transform(df['Category'])     
print("\nLabel Encoded Data:\n", df)  
def preprocess_text_data():     
print("\n---- 
TEXT DATA PREPROCESSING ----\n")     
nltk.download('punkt')     
nltk.download('stopwords')     
nltk.download('wordnet')  
text = "Natural Language Processing is a field of AI that focuses on text and 
speech data."  
print("Original Text:", text)  
# Tokenization     
= 
tokens 
word_tokenize(text)     
print("\nTokenized 
Words:", tokens)  
# Stopword Removal  
stop_words = set(stopwords.words('english'))  
41  
  
42  
  
    filtered_tokens = [word for word in tokens if word.lower() not in stop_words]     
print("\nTokens after Stopword Removal:", filtered_tokens)  
      
    # Stemming     
stemmer = 
PorterStemmer()  
    stemmed_tokens = [stemmer.stem(word) for word in filtered_tokens]     
print("\nStemmed Words:", stemmed_tokens)  
      
    # Lemmatization  
    lemmatizer = WordNetLemmatizer()  
    lemmatized_tokens = [lemmatizer.lemmatize(word) for word in filtered_tokens]     
print("\nLemmatized Words:", lemmatized_tokens)  
  
def preprocess_image():     print("\n---- 
IMAGE PREPROCESSING ----\n")  
    img = cv2.imread('sample.jpg', cv2.IMREAD_COLOR)  # Load 
an image     if img is None:  
        print("Sample image not found. Please use a valid image 
path.")         return  
      
    print("Original Image Shape:", img.shape)  
      
    # Convert to Grayscale  
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)     
print("\nConverted to Grayscale.")  
      
    # Resizing  
    resized = cv2.resize(gray, (100, 100))     
print("\nResized Image Shape:", 
resized.shape)  
      
    # Histogram Equalization     
equalized = 
cv2.equalizeHist(resized)     
print("\nHistogram Equalization 
Applied.") 
plt.figure(figsize=(10,5))  
plt.subplot(1, 3, 1), plt.imshow(gray, cmap='gray'), plt.title('Grayscale')  
plt.subplot(1, 3, 2), plt.imshow(resized, cmap='gray'), plt.title('Resized')     
plt.subplot(1, 3, 3), plt.imshow(equalized, cmap='gray'), plt.title('Equalized')     
plt.show()  
def preprocess_time_series():  
print("\n---- TIME SERIES DATA PREPROCESSING ---
\n")     
date_rng = pd.date_range(start='1/1/2020', periods=10, 
freq='D')  
ts_data 
= 
pd.DataFrame({'Date': 
date_rng, 
'Value': 
np.random.randn(10).cumsum()})     ts_data.set_index('Date', inplace=True)     
print("Original Time Series Data:\n", ts_data)  
# Seasonal Decomposition  
decomposition 
= 
model='additive', period=3)     
# Box-Cox Transformation  
seasonal_decompose(ts_data, 
decomposition.plot()     plt.show()  
ts_data['Transformed'], _ = boxcox(ts_data['Value'] - ts_data['Value'].min() + 1)     
print("\nBox-Cox Transformed Data:\n", ts_data)  
def main():     
df_scaled = 
preprocess_numerical_data()     
preprocess_categorical_data()     
preprocess_text_data()  
preprocess_image()  # Make sure you have 'sample.jpg' in the 
working directory     
preprocess_time_series() if __name__ == 
"__main__":  
main() 
43  
import 
numpy 
as 
np 
import 
pandas 
as 
pd 
import 
cv2 
import 
nltk  
import matplotlib.pyplot as plt from sklearn.impute import 
SimpleImputer from sklearn.preprocessing import MinMaxScaler, 
StandardScaler, RobustScaler, OneHotEncoder, LabelEncoder from 
sklearn.decomposition 
sklearn.feature_extraction.text 
import 
import 
PCA 
TfidfVectorizer 
from 
from 
nltk.tokenize import word_tokenize from nltk.corpus import 
stopwords 
from 
WordNetLemmatizer 
nltk.stem 
from 
import 
PorterStemmer, 
statsmodels.tsa.seasonal 
import 
seasonal_decompose from scipy.stats import boxcox from 
imblearn.over_sampling 
import 
SMOTE 
sklearn.feature_selection import SelectKBest, chi2  
def preprocess_numerical_data():  
from 
print("\n---- NUMERICAL DATA PREPROCESSING ----\n")  
400, 
df = pd.DataFrame({'A': [1, 2, np.nan, 4, 5], 'B': [10, np.nan, 30, 40, 50], 'C': [100, 200,  
300, 
np.nan]})     
print("Original 
Data:\n", df)  
# Handling Missing Values  
imputer = SimpleImputer(strategy='mean')  
df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)     
print("\nImputed Data:\n", df_imputed)  
44  
# Scaling  
scaler = StandardScaler()  
df_scaled = pd.DataFrame(scaler.fit_transform(df_imputed), columns=df.columns)     
print("\nStandard Scaled Data:\n", df_scaled)  
return df_scaled  
def preprocess_categorical_data():  
print("\n---- CATEGORICAL DATA PREPROCESSING ----\n")  
df = pd.DataFrame({'Category': ['Apple', 'Banana', 'Apple', 'Mango', 'Banana']}) 
print("Original Categorical Data:\n", df)  
# One-Hot Encoding  
encoder 
OneHotEncoder(sparse_output=False)     
one_hot_encoded 
encoder.fit_transform(df[['Category']])     
= 
= 
df_one_hot = pd.DataFrame(one_hot_encoded, 
columns=encoder.get_feature_names_out())     
print("\nOne-Hot Encoded Data:\n", df_one_hot)  
# 
Label Encoding     
label_encoder 
= 
LabelEncoder()  
df['Encoded'] = label_encoder.fit_transform(df['Category'])     
print("\nLabel Encoded Data:\n", df)  
def preprocess_text_data():     
print("\n---- 
TEXT DATA PREPROCESSING ----\n")     
nltk.download('punkt')     
nltk.download('stopwords')     
nltk.download('wordnet')  
45  
text = "Natural Language Processing is a field of AI that focuses on text 
and speech data."
     print("Original Text:", text)  
# Tokenization     
= 
tokens 
word_tokenize(text)     
print("\nTokenized 
Words:", tokens)  
# Stopword Removal  
stop_words = set(stopwords.words('english'))  
filtered_tokens = [word for word in tokens if word.lower() not in stop_words]     
print("\nTokens after Stopword Removal:", filtered_tokens)  
# 
Stemming 
stemmer 
= 
PorterStemmer(
)  
stemmed_tokens = [stemmer.stem(word) for word in filtered_tokens]     
print("\nStemmed Words:", stemmed_tokens)  
# Lemmatization  
lemmatizer = WordNetLemmatizer()  
lemmatized_tokens = [lemmatizer.lemmatize(word) for word in filtered_tokens]     
print("\nLemmatized Words:", lemmatized_tokens)  
def preprocess_image():     
print("\n---- 
IMAGE PREPROCESSING ----\n")  
img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)  # 
Dummy image     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)     
resized 
= cv2.resize(gray, (50, 50))     
cv2.equalizeHist(resized)  
plt.figure(figsize=(10,5))  
equalized 
= 
46  
plt.subplot(1, 3, 1), plt.imshow(gray, cmap='gray'), plt.title('Grayscale')     
plt.subplot(1, 3, 2), plt.imshow(resized, cmap='gray'), plt.title('Resized')     
plt.subplot(1, 3, 3), plt.imshow(equalized, cmap='gray'), plt.title('Equalized')     
plt.show()  
def preprocess_time_series():  
print("\n---- TIME SERIES DATA PREPROCESSING ---
\n")     
date_rng = pd.date_range(start='1/1/2020', periods=10, 
freq='D')  
ts_data 
= 
pd.DataFrame({'Date': 
date_rng, 
'Value': 
np.random.randn(10).cumsum()})     ts_data.set_index('Date', inplace=True)     
print("Original Time Series Data:\n", ts_data)  
decomposition 
= 
model='additive', period=3)     
seasonal_decompose(ts_data, 
decomposition.plot()     plt.show()  
ts_data['Transformed'], _ = boxcox(ts_data['Value'] - ts_data['Value'].min() + 1) 
print("\nBox-Cox Transformed Data:\n", ts_data)  
def preprocess_imbalanced_data():     
print("\n---- IMBALANCED DATA HANDLING ----\n")     
X = np.random.rand(100, 2)  
y = np.concatenate((np.zeros(90), np.ones(10)))  # Imbalanced 
data     
smote = SMOTE()  
X_resampled, y_resampled = smote.fit_resample(X, y)     
print("Original 
class 
np.bincount(y.astype(int)))  
print("Resampled 
np.bincount(y_resampled.astype(int))) 
preprocess_numerical_data()     
distribution:", 
class 
def 
distribution:", 
main():     
preprocess_categorical_data()     
preprocess_text_data()     
preprocess_time_series()     
preprocess_image()     
preprocess_imbalanced_data() import 
numpy as np import matplotlib.pyplot as plt import networkx as nx 
import torch import torch.nn as nn import torch.optim as optim  
47  
from torch.utils.data import DataLoader, TensorDataset  
# Define a synthetic smart city network 
num_nodes = 20  # Number of locations 
in the city  
graph = nx.erdos_renyi_graph(num_nodes, p=0.3, seed=42)  # Random city road network  
# Assign random weights (distances) 
to edges for u, v in graph.edges():  
graph[u][v]['weight'] = np.random.randint(1, 20)  
# Convert graph to adjacency matrix 
adj_matrix 
= 
nx.to_numpy_array(graph)  
# Generate synthetic data for city parameters 
num_samples = 1000  
traffic_density = np.random.uniform(0, 1, (num_samples, num_nodes))  # Traffic 
congestion levels  
energy_usage = np.random.uniform(0, 1, (num_samples, num_nodes))  # 
Energy consumption pollution_levels = np.random.uniform(0, 1, 
(num_samples, num_nodes))  # Air pollution  
# Combine city features into a single dataset  
features 
= 
np.hstack([traffic_density, 
energy_usage, 
pollution_levels]) labels = (traffic_density.mean(axis=1) + 
energy_usage.mean(axis=1) + pollution_levels.mean(axis=1)) / 3  
labels = (labels > 0.5).astype(int)  # Smart city optimization outcome (1: Optimize, 0: 
No change)  
# Convert to tensors  
X_tensor = torch.tensor(features, dtype=torch.float32) 
y_tensor 
= 
dtype=torch.float32).unsqueeze(1)  
torch.tensor(labels, 
48  
# Create DataLoader  
dataset 
= TensorDataset(X_tensor, y_tensor) 
dataloader = DataLoader(dataset, batch_size=32, 
shuffle=True)  
# 
Define a simple AI-based smart city 
optimization 
model 
SmartCityNN(nn.Module):     
__init__(self):  
super(SmartCityNN, 
self).__init__()         
self.fc1 = 
nn.Linear(features.shape[1], 
self.fc2 
self.fc3 
= nn.Linear(16, 
= nn.Linear(8, 
self.sigmoid = nn.Sigmoid()  
def forward(self, x):  
x 
= 
torch.relu(self.fc1(x))         
x 
= 
torch.relu(self.fc2(x))         
x 
= 
self.sigmoid(self.fc3(
x))
         return x  
# 
class 
def 
16)         
8)         
1)         
Initialize model, loss function, and 
optimizer model = SmartCityNN() criterion 
= 
nn.BCELoss() 
optimizer 
= 
optim.Adam(model.parameters(), lr=0.001)  
# Training loop 
epochs = 10 
train_losses = [] 
49  
for epoch in 
range(epochs):  
total_loss = 0     
dataloader:       
for X_batch, y_batch in 
  optimizer.zero_grad()      
   output 
= model(X_batch)         
y_batch)         
loss = criterion(output, 
loss.backward()         
optimizer.step()         
total_loss += loss.item()     
len(dataloader)     
avg_loss = total_loss / 
train_losses.append(avg_loss)     
print(f"Epoch 
{avg_loss:.4f}")  
# 
Generate 
{epoch+1}/{epochs}, 
Training 
plt.figure(figsize=(8, 5))  
plt.plot(range(1, 
Loss 
epochs+1), 
Chart 
Loss: 
train_losses, 
marker='o', 
label='Train Loss') plt.xlabel('Epochs') plt.ylabel('Loss')  
plt.title('Training Loss for Smart City Optimization')  
plt.legend() 
plt.grid(True
) plt.show()  
# Generate City Network 
Visualization 
plt.figure(figsize=(8, 5)) pos 
= nx.spring_layout(graph, 
seed=42)  
nx.draw(graph, pos, with_labels=True, node_size=500, node_color='lightblue', 
edge_color='gray')  
labels = nx.get_edge_attributes(graph, 'weight') 
nx.draw_networkx_edge_labels(graph, 
pos, 
edge_labels=labels) plt.title('Smart City Road 
Network') plt.show()




