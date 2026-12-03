import torchvision, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torch.optim as optim

def Run():

    dataset = torchvision.datasets.ImageFolder(root="Data/Train", transform=None)
    print(dataset)

    model = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Flatten(),
        nn.Linear(64 * 56 * 56, 128),
        nn.ReLU(),
        nn.Linear(128, 10)
    ).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    print(model)


    Xtrain_t = torch.tensor(np.array([np.array(img[0]) for img in dataset]), dtype=torch.float32).permute(0, 3, 1, 2)
    Ytrain_t = torch.tensor(np.array([img[1] for img in dataset]), dtype=torch.long)

    print(Xtrain_t.shape, Ytrain_t.shape)

    model.train()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    test_loss, test_accuracy = model.eval(Xtrain_t, Ytrain_t, batch_size=32)

    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")