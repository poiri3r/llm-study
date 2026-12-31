import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

#데이터 준비
X_train = torch.tensor([
    [-1.2, 3.1],
    [-0.9, 2.9],
    [-0.5, 2.6],
    [2.3, -1.1],
    [2.7, -1.5]
])
y_train = torch.tensor([0,0,0,1,1])

X_test = torch.tensor([
    [-0.8, 2.8],
    [2.6, -1.6]        
])
y_test = torch.tensor([0,1])

class ToyDataset(Dataset):
    def __init__(self, X, y):
        self.features = X
        self.labels = y
    def __getitem__(self, index):
        one_x = self.features[index]
        one_y = self.labels[index]
        return one_x, one_y
    def __len__(self):
        return self.labels.shape[0]
train_ds = ToyDataset(X_train, y_train)
test_ds = ToyDataset(X_test,y_test)


train_loader = DataLoader(
    dataset=train_ds,
    batch_size=2,
    shuffle=True,
    num_workers=0,
    drop_last=True
)

test_loader = DataLoader(
    dataset=test_ds,
    batch_size=2,
    shuffle=False,
    num_workers=0,
    drop_last=False
)

class NeuralNetwork(torch.nn.Module):
    #inputs, outputs
    def __init__(self, num_inputs, num_outputs):
        super().__init__()

        #self.layers라는 신경망 객체
        self.layers = torch.nn.Sequential(

            #첫번째 은닉층 : num_inputs -> 30개로 출력
            torch.nn.Linear(num_inputs, 30),  #선형 Linear 함수   
            torch.nn.ReLU(),                  #비선형 ReLU함수

            #두번째 은닉층 : 30개를 받아서 -> 20개로 출력
            torch.nn.Linear(30,20), 
            torch.nn.ReLU(),

            #출력층 : 2번째 은닉층의 20개를 input -> num_outputs으로 출력
            torch.nn.Linear(20, num_outputs),
        )
    def forward(self, x):
        logits = self.layers(x)
        return logits
    
model = NeuralNetwork(num_inputs=2, num_outputs=2)
    #optimizer = 계산된 기울기를 보고, 가중치를 실제로 고치는 걸 담당, SGD = 확률적 경사 하강법
optimizer = torch.optim.SGD(
        #lr = 학습률(learing rate) 
    model.parameters(), lr=0.1
)

num_epochs = 5 
for epoch in range(num_epochs):

    model.train()
    for batch_idx, (features, labels) in enumerate(train_loader):
        logits = model(features)

        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"epoch: {epoch+1:03d}/{num_epochs:03d}"
        f" | 배치 : {batch_idx+1:03d}/{len(train_loader):03d}"
        f" | 훈련 손실 : {loss:.2f}")
        
        #weight_size = sum(p.abs().sum().item() for p in model.parameters())
        #if (epoch + 1) % 1 == 0:
        #    print(f"epoch {epoch+1:03d} | loss {loss.item():.4f} | 가중치 크기 {weight_size:.1f}")
    model.eval()
with torch.no_grad():
    outputs = model(X_train)
    predictions = torch.argmax(outputs, dim=1)
    print(predictions)
    correct = torch.sum(predictions == y_train)
    print(correct)
torch.save(model.state_dict(), "model.pth")