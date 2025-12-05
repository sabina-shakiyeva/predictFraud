import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


df = pd.read_excel("fraud_dataset.xlsx")

X = df.drop("target", axis=1).values
y = df["target"].values


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
y_test = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)


train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=32)



class FraudNet(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


model = FraudNet(X_train.shape[1])
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


EPOCHS = 40

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch + 1}/{EPOCHS} | Loss: {total_loss:.4f}")


model.eval()
correct = 0
total = 0

with torch.no_grad():
    for batch_x, batch_y in test_loader:
        logits = model(batch_x)
        preds = torch.sigmoid(logits)
        predicted = (preds > 0.5).float()

        correct += (predicted == batch_y).sum().item()
        total += batch_y.size(0)

acc = correct / total * 100
print(f"\nTest Accuracy: {acc:.2f}%")



def predict_fraud(amount, time_of_day, distance, is_int, past_fraud):
    model.eval()
    x = torch.tensor([[amount, time_of_day, distance, is_int, past_fraud]],
                     dtype=torch.float32)
    with torch.no_grad():
        logit = model(x)
        prob = torch.sigmoid(logit).item()
        return prob * 100


risk = predict_fraud(
    amount=2500,
    time_of_day=3,
    distance=40,
    is_int=1,
    past_fraud=2
)

print(f"\n Yeni əməliyyat üçün Fırıldaq Riski: {risk:.2f}%")
