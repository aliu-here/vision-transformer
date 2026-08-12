import csv 
import matplotlib.pyplot as plt

data = [x for x in csv.reader(open(input("type file: ")))]

plt.plot([int(x[0]) for x in data[1:]], [float(x[1]) for x in data[1:]])
plt.show()

