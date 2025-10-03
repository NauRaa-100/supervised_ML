#===================================================
#Regressions
#===================================================
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

X, y = load_diabetes(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("MSE:", mean_squared_error(y_test, y_pred))

print("---------Seperate----------")
#===========================
#Exercises 
#===========================
#1

import pandas as pd 
d= {
    "Hours" :[1,2,3,4,5,6,7] ,
    'Scores':[20,40,50,65,80,85,90],
}
df=pd.DataFrame(d)

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# X = feature (hours), y = target (scores)
X = df[["Hours"]]   
y = df["Scores"]    

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("MSE:", mean_squared_error(y_test, y_pred))
print("Predicted score for 8 hours:", model.predict([[8]]))

print("---------Seperate----------")

#2
house={
    'size_m2':[50,60,80,100,120,150,200] ,
    'price_k$' :[100,120,150,200,240,300,400]
}
#Loading dataset
df=pd.DataFrame(house)
x=df[['size_m2']]
y=df['price_k$']

#Spliting 
x_train ,x_test ,y_train , y_test=train_test_split(x,y,test_size=0.2,random_state=42)
#training model
model=LinearRegression()
model.fit(x_train,y_train)
#prediction
y_pred=model.predict(x_test)
print('mse:-',mean_squared_error(y_test,y_pred))
#with 180 meters
from numpy import round
print('Predicted price for 180 meters :',round(model.predict([[180]])))
print("---------Seperate----------")
import numpy as np
#3
f= {
    'years':np.arange(1,9),
    'salary':[3000,3500,4000,4500,5000,6000,7000,8500]

}
df=pd.DataFrame(f)
x=df[['years']]
y=df['salary']
x_train ,x_test , y_train ,y_test =train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print('mse:-',round(mean_squared_error(y_test,y_pred)))
print('someone has experience for 10 years :',model.predict([[10]]))
print("---------Seperate----------")
#4
n={
    'speed':[40,50,60,70,80,90,100],
    'fuel_consumption':[5.5,6.0,7.0,7.5,8.0,9.5,11.0]
}
df=pd.DataFrame(n)
#when speed = 75
x=df[['speed']]
y=df['fuel_consumption']
x_train ,x_test ,y_train ,y_test =train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(x_train,y_train)

y_pred= model.predict(x_test)
print('Fuel consumption When speed = 75 km/h :-',model.predict([[75]]))
print('mse',mean_squared_error(y_test,y_pred))
print("---------Seperate----------")

#===================================================
#Classification 
#===================================================

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

X, y = load_iris(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = LogisticRegression(max_iter=200)
clf.fit(X_train, y_train)

accuracy = clf.score(X_test, y_test)
print("Accuracy:", accuracy)
print("---------Seperate----------")

#============================
#1
emails = {
    "words_count":[50, 300, 120, 600, 80, 1000, 30, 450],
    "has_link":[0, 1, 1, 1, 0, 1, 0, 1],  
    "spam":[0, 1, 0, 1, 0, 1, 0, 1]        
}

df=pd.DataFrame(emails)
x=df[['words_count','has_link']]
y=df['spam']
x_train ,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
clf=LogisticRegression(max_iter=200)
clf.fit(x_train,y_train)

accuracy=clf.score(x_test,y_test)
print('accuracy :- ',accuracy)
print(clf.predict([[200,1]]))

print("---------Seperate----------")
#================================
#2

loans = {
    "income_k$":[15, 30, 45, 60, 20, 80, 100, 25],
    "credit_score":[300, 600, 650, 700, 400, 750, 800, 500],
    "approved":[0, 1, 1, 1, 0, 1, 1, 0]   
}
df=pd.DataFrame(loans)
x=df[['income_k$','credit_score']]
y=df['approved']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
clf= LogisticRegression(max_iter=200)
clf.fit(x_train,y_train)
acc=clf.score(x_test,y_test)
print(acc)
print('Approved prediction when salary = 75k and credit score = 720 :-',clf.predict([[50,720]]))
print("---------Seperate----------")
#3

patients = {
    "temperature":[36.5, 37.2, 39.0, 38.5, 36.8, 40.0, 37.8, 38.9],
    "cough":[0, 0, 1, 1, 0, 1, 1, 1],   
    "fever":[0, 0, 1, 1, 0, 1, 1, 1]   
}

df=pd.DataFrame(patients)
x=df[['temperature','cough']]
y=df['fever']

x_train ,x_test ,y_train ,y_test =train_test_split(x,y,test_size=0.2,random_state=42)
clf=LogisticRegression(max_iter=200)
clf.fit(x_train,y_train)
acc=clf.score(x_test,y_test)
print(acc)
print('fever when temp.. =38.0 and cough=1 :=',clf.predict([[38.0,1]]))
print("---------Seperate----------")

#4
fruits = {
    "weight_g":[120, 130, 150, 160, 180, 200, 170, 140],
    "color_red":[1, 1, 1, 0, 0, 0, 0, 1],
    "fruit":[1, 1, 1, 0, 0, 0, 0, 1]        
}

df=pd.DataFrame(fruits)
x=df[['weight_g','color_red']]
y=df['fruit']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
clf=LogisticRegression(max_iter=200)
clf.fit(x_train,y_train)
acc=clf.score(x_test,y_test)
print('fruit pred.. when weight is 155 and color is red = 1',clf.predict([[155,1]]))
print("---------Seperate----------")

#=======================================================
#Exam about Regression & Classification
#=======================================================

#1

sales_data = {
    "advertising_budget":[5000, 10000, 15000, 20000, 25000, 30000],
    "store_size":[100, 150, 200, 250, 300, 400],
    "sales":[50, 80, 120, 150, 200, 250]   
}
df = pd.DataFrame(sales_data)

x=df[['advertising_budget','store_size']]
y=df['sales']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

#prediction for continous number = linear regression 
model=LinearRegression()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print('sales when advs.. =15000 and store size =300 :=',model.predict([[15000,300]]))
print('MSE:=',mean_squared_error(y_test,y_pred))
print("---------Seperate----------")
#2
insurance = {
    "age":[25, 30, 35, 40, 45, 50, 55, 60],
    "smoker":[0, 1, 0, 1, 0, 1, 0, 1],
    "disease":[0, 1, 0, 1, 0, 1, 0, 1]
}
df = pd.DataFrame(insurance)
x=df[['age','smoker']]
y=df['disease']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
# has to label so its classification = logistic regression 
clf=LogisticRegression(max_iter=200)
clf.fit(x_train,y_train)
print('disease when age 45 and not smoker = 0 :=',clf.predict([[45,0]]))
acc=clf.score(x_test,y_test)
print(acc)

print("---------Seperate----------")
#3

cars = {
    "car_age":[1, 2, 3, 5, 7, 10],
    "mileage":[10000, 20000, 35000, 60000, 90000, 120000],
    "resale_value":[20000, 18000, 15000, 12000, 8000, 5000]
}
df = pd.DataFrame(cars)
x=df[['car_age','mileage']]
y=df['resale_value']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
#prediction for continous number = linear regression 
model=LinearRegression()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print('price when car age = 5 and mileage = 70k :=',model.predict([[5,70000]]))
print('MSE:=',mean_squared_error(y_test,y_pred))
print("---------Seperate----------")

#4
loansi = {
    "income":[2000, 3000, 4000, 5000, 6000, 8000, 10000],
    "loan_amount":[10000, 20000, 30000, 40000, 50000, 60000, 80000],
    "approved":[0, 0, 1, 1, 1, 1, 1]
}
df = pd.DataFrame(loansi)

x=df[['income','loan_amount']]
y=df['approved']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
# has to label so its classification = logistic regression 
clf=LogisticRegression(max_iter=200)
clf.fit(x_train,y_train)
print(clf.predict([[6000,50000]]))
print("---------Seperate----------")
#5
jobs = {
    "years_experience":[1, 3, 5, 7, 10, 12],
    "education_level":[0, 0, 1, 1, 2, 2],
    "salary":[2000, 3000, 5000, 6000, 8000, 10000]
}
df = pd.DataFrame(jobs)
x=df[['years_experience','education_level']]
y=df['salary']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(x_train,y_train)
print('salary when years=7 and master=2 :=',model.predict([[7,2]]))

print("---------Seperate----------")
#6
patients = {
    "temperature":[36.5, 37.0, 38.0, 39.0, 40.0, 38.5, 37.5, 39.5],
    "cough":[0, 0, 1, 1, 1, 1, 0, 1],
    "covid":[0, 0, 1, 1, 1, 1, 0, 1]
}
df = pd.DataFrame(patients)
x=df[['temperature','cough']]
y=df['covid']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
clf=LogisticRegression(max_iter=200)
clf.fit(x_train,y_train)
print('positive covid | negative covid :=',clf.predict([[38.5,1]]))
print("---------Seperate----------")
#==================================================
#simple linear regression 
#==================================================
#1

study = {
    "hours":[1, 2, 3, 4, 5, 6],
    "score":[20, 40, 50, 65, 80, 90]
}
df = pd.DataFrame(study)

x=df[['hours']]
y=df['score']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(x_train,y_train)
print('score of student studied 7 hours :=',model.predict([[7]]))
print("---------Seperate----------")
#2
cars = {
    "weight_kg":[800, 1000, 1200, 1500, 1800, 2000],
    "fuel_l_per_100km":[4, 5, 6, 7, 8, 9]
}
df = pd.DataFrame(cars)
x=df[['weight_kg']]
y=df['fuel_l_per_100km']

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(x_train,y_train)
print(f'fuel of car has weight 1300 kg :={round(model.predict([[1300]]))} km')

print("---------Seperate----------")
#3
health = {
    "age":[20, 25, 30, 35, 40, 50, 60],
    "bp":[110, 115, 120, 125, 130, 140, 150]
}
df = pd.DataFrame(health)
x=df[['age']]
y=df['bp']
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(x_train,y_train)
print(f'bp of age = 45 := {model.predict([[45]])}')

print("---------Seperate----------")
#=================================================
#Exam about Supervised Learning .. (A)
#=================================================
#predict with house size =110
#1
houses = {
    "size":[50, 60, 80, 100, 120, 150, 180, 200],
    "price":[100, 150, 200, 250, 300, 400, 450, 500]
}
df= pd.DataFrame(houses)
x=df[['size']]
y=df['price']
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print(f"'Price of house size = 110 is '{model.predict([[110]])}")
print('MSE',mean_squared_error(y_test,y_pred))
print("---------Seperate----------")

#predict if student studied 3.5 hours will pass or not
# 2
students = {
    "hours_study":[1,2,3,4,5,6,7,8],
    "passed":[0,0,0,1,1,1,1,1]
}
df=pd.DataFrame(students)
x=df[['hours_study']]
y=df['passed']
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
clf=LogisticRegression(max_iter=200)
clf.fit(x_train,y_train)
print(clf.predict([[3.5]]))
acc=clf.score(x_test,y_test)
print(acc)
print("---------Seperate----------")
#predict a salary for someone has 5 exp and age =31
#3
employees = {
    "experience":[1,2,3,4,5,6,7,8],
    "age":[22,25,27,30,32,35,37,40],
    "salary":[2000,2500,3000,3500,4000,4500,5000,5500]
}
df=pd.DataFrame(employees)
x=df[['experience','age']]
y=df['salary']
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(x_train,y_train)
print(model.predict([[5,31]]))
print("---------Seperate----------")
#predict diabetes for smoker and age 42
patients = {
    "age":[25,30,35,40,45,50,55,60],
    "smoker":[0,1,0,1,0,1,0,1],
    "diabetes":[0,1,0,1,0,1,0,1]
}
df=pd.DataFrame(patients)
x=df[['age','smoker']]
y=df['diabetes']
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
clf=LogisticRegression(max_iter=200)
clf.fit(x_train,y_train)
print(clf.predict([[42,1]]))
acc=clf.score(x_test,y_test)
print(acc)
print("---------Seperate----------")
#predict approved loan when income =4500 and amount = 20000
#5
loans = {
    "income":[2000,3000,4000,5000,6000,8000,10000],
    "loan_amount":[10000,15000,20000,25000,30000,40000,50000],
    "approved":[0,0,0,1,1,1,1]
}
df=pd.DataFrame(loans)
x=df[['income','loan_amount']]
y=df['approved']
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
clf=LogisticRegression(max_iter=200)
clf.fit(x_train,y_train)
print(clf.predict([[4500,20000]]))
print("---------Seperate----------")

#=================================================
#Exam about Supervised Learning .. (B)
#=================================================
#🔹 المطلوب: توقع الإيجار لو شقة مساحتها 85م وعدد غرفها 3.
#1
rent_data = {
    "area":[50, 60, 70, 80, 90, 100, 120, 150],
    "rooms":[1, 2, 2, 3, 3, 4, 4, 5],
    "rent":[2000, 2500, 3000, 3500, 4000, 4500, 5000, 6000]
}
df=pd.DataFrame(rent_data)
x=df[['area','rooms']]
y=df['rent']

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(x_train,y_train)
print(f'Rent when area = 85 and 3 rooms :={round(model.predict([[85,3]]))} $')
#🔹 احسب الـ MSE +
y_pred=model.predict(x_test)
print("MSE",mean_squared_error(y_test,y_pred))
from sklearn.metrics import r2_score
#  R² score.
print("pearson's R",r2_score(y_test,y_pred))
print("---------Seperate----------")
#🔹 المطلوب: توقع هل طالب عنده GPA = 3.3 وأنشطة = 1 هيقبل ولا لأ.
#2
students = {
    "GPA":[2.5, 2.7, 3.0, 3.2, 3.5, 3.8, 4.0],
    "activities":[0, 1, 0, 1, 0, 1, 1],
    "accepted":[0, 0, 1, 1, 1, 1, 1]
}
df= pd.DataFrame(students)
x=df[['GPA','activities']]
y=df['accepted']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
clf=LogisticRegression(max_iter=200)
clf.fit(x_train,y_train)
print(f'Accepted or refused {clf.predict([[3.3,1]])}')
#🔹 احسب الـ accuracy.
acc=clf.score(x_test,y_test)
print(acc)
print("---------Seperate----------")
#🔹 المطلوب: توقع سعر عربية عمرها 6 سنين وماشية 75000 كم.
#3
cars = {
    "age":[1, 2, 3, 5, 7, 10, 12],
    "mileage":[10000, 20000, 35000, 60000, 90000, 120000, 150000],
    "price":[20000, 18000, 16000, 13000, 10000, 7000, 5000]
}
df=pd.DataFrame(cars)
x=df[['age','mileage']]
y=df['price']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(x_train,y_train)
print(f'price when age 6 and milg.. 75000 := {model.predict([[6,75000]])}')
#🔹 احسب الـ MAE 
y_pred=model.predict(x_test)
from sklearn.metrics import mean_absolute_error
print('MAE:= ',mean_absolute_error(y_test,y_pred))
#  R².
print('R2:= ',r2_score(y_test,y_pred))
print("---------Seperate----------")
#🔹 المطلوب: توقع إذا مريض عمره 42 ووزنه 82 عنده سكر ولا لأ.
#4
patients = {
    "age":[25, 30, 35, 40, 45, 50, 55, 60],
    "weight":[60, 65, 70, 75, 80, 85, 90, 95],
    "diabetes":[0, 0, 0, 1, 1, 1, 1, 1]
}
df=pd.DataFrame(patients)
x=df[['age','weight']]
y= df['diabetes']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
clf=LogisticRegression(max_iter=200)
clf.fit(x_train,y_train)
print(f'If age 42 and weight 82:= {clf.predict([[42,82]])}')
#🔹 طلع الـ probabilities باستخدام predict_proba().
print(clf.predict_proba(x_test)) 
print("---------Seperate----------")
#🔹المطلوب: توقع راتب موظف خبرة 8 سنوات ومعاه جامعة (1).
#5
employees = {
    "experience":[1, 3, 5, 7, 10, 12, 15],
    "education":[0, 0, 1, 1, 2, 2, 2],
    "salary":[2000, 3000, 5000, 6000, 8000, 10000, 12000]
}
df=pd.DataFrame(employees)
x=df[['experience','education']]
y=df['salary']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print(f'salary when 8 exp and 1 edu:= {model.predict([[8,1]])}')
#🔹 احسب MSE.
print('MSE:= ',mean_squared_error(y_test,y_pred))