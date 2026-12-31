import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import time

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

def run(device_name):
    device = torch.device(device_name)

    # 모델은 매번 새로 만들어야 공정함 (안 그러면 두 번째는 이미 학습된 상태)
    model = NeuralNetwork(num_inputs=2, num_outputs=2)
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    if device_name == "cuda":
        torch.cuda.synchronize()       
    start = time.time()

    num_epochs = 5
    for epoch in range(num_epochs):
        model.train()
        for batch_idx, (features, labels) in enumerate(train_loader):
            features, labels = features.to(device), labels.to(device)
            logits = model(features)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    if device_name == "cuda":
        torch.cuda.synchronize()        # GPU: 끝까지 대기
    elapsed = time.time() - start

    print(f"[{device_name}] 걸린 시간: {elapsed:.4f}초")
    return elapsed


# 두 번 실행해서 비교
run("cpu")
run("cuda")