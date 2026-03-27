import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_confusion_matrix(cm, classes, title='Confusion Matrix', cmap=plt.cm.Blues):
    plt.figure(figsize=(15, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.show()

def class_accuracy(cm, classes):
    acc = cm.diagonal() / cm.sum(axis=1)
    for i, a in enumerate(acc):
        print(f"Accuracy for class {classes[i]}: {a*100:.2f}%")
