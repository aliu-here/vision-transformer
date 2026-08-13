import csv
import sys
import matplotlib.pyplot as plt
import glob


fig, axs = plt.subplots(1,2)
#folder = sys.argv[1]
#data = [x for x in csv.reader(open(folder + "loss.csv"))]

loss_files = [x for x in glob.glob("./*/loss.csv")]
print(loss_files)

for file in loss_files:
    data = [x for x in csv.reader(open(file))] 
    if len(data) < 500:
        continue
    print(data)
    x_vals, y_vals = [int(x[0]) for x in data], [float(x[1]) for x in data]
    if ("bs128" not in file):
        y_vals = [x / 4 for x in y_vals]
    axs[0].plot(x_vals, y_vals)
    axs[0].text(x_vals[-1], y_vals[-1], file.split('/')[-2])

loss_files = [x for x in glob.glob("./*/validation_loss.csv")]
print(loss_files)

for file in loss_files:
    data = [x for x in csv.reader(open(file))] 
    if (len(data) < 50):
        continue
    print(data)
    x_vals, y_vals = [int(x[0]) for x in data], [float(x[1]) for x in data]
    axs[1].plot(x_vals, y_vals)
    axs[1].text(x_vals[-1], y_vals[-1], file.split('/')[-2])

#validation_data = []

#try:
#    validation_data = [x for x in csv.reader(open(folder + "validation_loss.csv"))]
#    plt.plot([int(x[0]) for x in validation_data], [float(x[1]) for x in validation_data])
#except:
#    pass

plt.show()

