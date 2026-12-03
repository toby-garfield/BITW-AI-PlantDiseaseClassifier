from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import pandas as pd

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix


# set the folders and save locations
projectRoot = Path(__file__).resolve().parents[1]
trainDir = projectRoot / "Data" / "train"
testDir = projectRoot / "Data" / "test"
modelPath = projectRoot / "plant_disease_cnn.pth"
reportPath = projectRoot / "classification_report.txt"

# training settings
imageSize = 128
batchSize = 32
epochs = 2 #10
learningRate = 0.001


class PlantDiseaseCNN(nn.Module):
    # create the cnn model
    def __init__(self, numClasses):
        super().__init__()

        # find useful features in the images
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # make the output a fixed size
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        # use the features to identify the disease
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, numClasses),
        )

    # pass the image through the model
    def forward(self, images):
        images = self.features(images)
        return self.classifier(images)


def showDataStats(data, name):
    # count the images in each class
    classCounts = Counter(data.targets)
    totalImages = len(data)

    print(f"\n{name} data")
    print("-" * 40)
    print(f"total images: {totalImages}")
    print(f"number of classes: {len(data.classes)}")

    # show the number and percentage of images in each class
    for className, classIndex in data.class_to_idx.items():
        count = classCounts[classIndex]
        percentage = count / totalImages * 100

        print(
            f"{className}: {count} images "
            f"({percentage:.1f}%)"
        )


def showResults(trainData, testData, accuracyHistory,
               lossHistory, testAccuracy, testLoss,
               testCorrect, testTotal, classReport, matrix):

    classNames = trainData.classes

    # save all graphs in the project folder
    graphDir = projectRoot / "results"
    graphDir.mkdir(exist_ok=True)

    # compare the number of training and test images
    trainCounts = Counter(trainData.targets)
    testCounts = Counter(testData.targets)

    dataTable = pd.DataFrame({
        "training images": [
            trainCounts[i] for i in range(len(classNames))
        ],
        "test images": [
            testCounts[i] for i in range(len(classNames))
        ],
    }, index=classNames)

    print("\nimage counts by disease")
    print("-" * 40)
    print(dataTable.to_string())

    # show the number of images in each class
    dataTable.plot(
        kind="bar",
        figsize=(10, 5)
    )

    plt.title("images by disease")
    plt.xlabel("disease")
    plt.ylabel("number of images")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(graphDir / "class_distribution.png")
    plt.show()

    # show how accuracy and loss changed during training
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(
        range(1, len(accuracyHistory) + 1),
        accuracyHistory,
        marker="o"
    )
    axes[0].set_title("training accuracy")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("accuracy")
    axes[0].set_ylim(0, 1)

    axes[1].plot(
        range(1, len(lossHistory) + 1),
        lossHistory,
        marker="o"
    )
    axes[1].set_title("training loss")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("loss")

    plt.tight_layout()
    plt.savefig(graphDir / "training_results.png")
    plt.show()

    # show the final test results
    print("\ntest results")
    print("-" * 40)
    print(f"test images: {testTotal}")
    print(f"correct predictions: {testCorrect}")
    print(f"incorrect predictions: {testTotal - testCorrect}")
    print(f"test accuracy: {testAccuracy:.2%}")
    print(f"test loss: {testLoss:.4f}")

    # turn the classification report into a table
    reportTable = pd.DataFrame(classReport).transpose()

    # keep the disease classes and summary scores
    reportTable = reportTable.loc[
        classNames + ["macro avg", "weighted avg"]
    ]

    print("\nresults by disease")
    print("-" * 40)
    print(reportTable.round(3).to_string())

    # save the table as a csv file
    reportTable.to_csv(graphDir / "classification_table.csv")

    # display the classification table as a graph
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis("off")

    table = ax.table(
        cellText=reportTable.round(2).values,
        rowLabels=reportTable.index,
        colLabels=reportTable.columns,
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)

    plt.title("classification results")
    plt.tight_layout()
    plt.savefig(graphDir / "classification_table.png")
    plt.show()

    # show which diseases the model confused
    fig, ax = plt.subplots(figsize=(10, 8))

    image = ax.imshow(matrix)

    ax.set_title("confusion matrix")
    ax.set_xlabel("predicted disease")
    ax.set_ylabel("actual disease")

    ax.set_xticks(range(len(classNames)))
    ax.set_yticks(range(len(classNames)))

    ax.set_xticklabels(classNames, rotation=45, ha="right")
    ax.set_yticklabels(classNames)

    # show the number inside each square
    for row in range(len(matrix)):
        for col in range(len(matrix)):
            ax.text(
                col,
                row,
                matrix[row, col],
                ha="center",
                va="center"
            )

    fig.colorbar(image)
    plt.tight_layout()
    plt.savefig(graphDir / "confusion_matrix.png")
    plt.show()

    # save the main results to a text file
    with open(reportPath, "w", encoding="utf-8") as file:
        file.write("plant disease classification results\n")
        file.write("=" * 40 + "\n\n")

        file.write(f"training images: {len(trainData)}\n")
        file.write(f"test images: {len(testData)}\n")
        file.write(f"disease classes: {len(classNames)}\n\n")

        file.write(f"test accuracy: {testAccuracy:.2%}\n")
        file.write(f"test loss: {testLoss:.4f}\n")
        file.write(f"correct predictions: {testCorrect}\n")
        file.write(f"incorrect predictions: {testTotal - testCorrect}\n\n")

        file.write("results by disease\n")
        file.write(reportTable.round(3).to_string())

    print(f"\nreport saved to: {reportPath}")
    print(f"graphs saved to: {graphDir}")

def run():
    # check that the dataset folders exist
    if not trainDir.exists() or not testDir.exists():
        raise FileNotFoundError(
            f"Could not find dataset folders. Expected:\n"
            f"  {trainDir}\n  {testDir}\n"
            "Check the folder names and capitalisation."
        )

    # prepare the training images and make small changes to them
    trainTransforms = transforms.Compose([
        transforms.Resize((imageSize, imageSize)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    # prepare the test images
    testTransforms = transforms.Compose([
        transforms.Resize((imageSize, imageSize)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    # load the images from the folders
    trainData = datasets.ImageFolder(
        root=str(trainDir),
        transform=trainTransforms,
    )

    testData = datasets.ImageFolder(
        root=str(testDir),
        transform=testTransforms,
    )

    # make sure both folders use the same classes
    if trainData.class_to_idx != testData.class_to_idx:
        raise ValueError(
            "The class folders in Data/train and Data/test do not match."
        )

    # check that the folders contain images
    if len(trainData) == 0 or len(testData) == 0:
        raise ValueError("The training or testing folder is empty.")

    # show information about the dataset
    print("\nplant disease classification")
    print("=" * 40)

    showDataStats(trainData, "training")
    showDataStats(testData, "testing")

    # split the images into batches
    trainLoader = DataLoader(
        trainData,
        batch_size=batchSize,
        shuffle=True
    )

    testLoader = DataLoader(
        testData,
        batch_size=batchSize,
        shuffle=False
    )

    # use the gpu if available
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # create the model
    model = PlantDiseaseCNN(
        len(trainData.classes)
    ).to(device)

    # measure how wrong the predictions are
    lossFunction = nn.CrossEntropyLoss()

    # update the model to improve its predictions
    optimizer = optim.Adam(
        model.parameters(),
        lr=learningRate
    )

    # store the results from each training round
    accuracyHistory = []
    lossHistory = []

    print(f"\nusing: {device}")
    print(f"training images: {len(trainData)}")
    print(f"test images: {len(testData)}")
    print(f"disease classes: {len(trainData.classes)}")
    print(f"training for {epochs} epochs\n")

    # train the model over several rounds
    for epoch in range(epochs):
        model.train()

        totalLoss = 0.0
        correct = 0
        total = 0

        # train using one batch at a time
        for images, labels in trainLoader:
            images = images.to(device)
            labels = labels.to(device)

            # clear old gradients
            optimizer.zero_grad()

            # make predictions
            outputs = model(images)

            # compare predictions with the correct labels
            loss = lossFunction(outputs, labels)

            # calculate how the model should improve
            loss.backward()

            # update the model weights
            optimizer.step()

            # count the loss and correct predictions
            totalLoss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        # calculate the average results
        epochLoss = totalLoss / total
        epochAccuracy = correct / total

        # save the results for the graphs
        accuracyHistory.append(epochAccuracy)
        lossHistory.append(epochLoss)

        # show the results for this round
        print(
            f"epoch {epoch + 1}/{epochs} | "
            f"loss: {epochLoss:.4f} | "
            f"accuracy: {epochAccuracy:.2%}"
        )

    # test the model using images it did not train on
    model.eval()

    testLoss = 0.0
    testCorrect = 0
    testTotal = 0

    allPredictions = []
    allLabels = []

    # stop gradient calculations during testing
    with torch.no_grad():
        for images, labels in testLoader:
            images = images.to(device)
            labels = labels.to(device)

            # make predictions
            outputs = model(images)

            # calculate how wrong the predictions are
            loss = lossFunction(outputs, labels)

            # get the predicted class for each image
            predictions = outputs.argmax(dim=1)

            # count the test results
            testLoss += loss.item() * images.size(0)
            testCorrect += (predictions == labels).sum().item()
            testTotal += labels.size(0)

            # save predictions and correct answers
            allPredictions.extend(predictions.cpu().tolist())
            allLabels.extend(labels.cpu().tolist())

    # calculate the final test results
    testAccuracy = testCorrect / testTotal
    averageTestLoss = testLoss / testTotal

    # create the report for each disease
    classReport = classification_report(
        allLabels,
        allPredictions,
        labels=range(len(testData.classes)),
        target_names=testData.classes,
        zero_division=0,
        output_dict=True
    )

    # work out which classes were confused
    matrix = confusion_matrix(
        allLabels,
        allPredictions,
        labels=range(len(testData.classes))
    )

    # display the graphs and tables
    showResults(
        trainData,
        testData,
        accuracyHistory,
        lossHistory,
        testAccuracy,
        averageTestLoss,
        testCorrect,
        testTotal,
        classReport,
        matrix
    )

    # save the trained model for later use
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": trainData.classes,
            "image_size": imageSize,
        },
        modelPath,
    )

    print(f"\nmodel saved to: {modelPath}")


# run the program when this file is started
if __name__ == "__main__":
    run()
