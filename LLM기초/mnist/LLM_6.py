import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from my_digits import load_my_digits
#해야하는거
#NeuralNetwork 함수, 데이터 로더, 이미지 to Tensor

#0~255값을 tensor에 들어갈 0~1로 변환
transform =  transforms.Compose([
    transforms.ToTensor(), #0~255 -> 0~1
    transforms.Normalize((0.1307,),(0.3081,)), #평균이 0으로 정규화
])

#데이터 다운로드
#train_set = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
#test_set = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
test_set, paths = load_my_digits("my_digits")
#데이터 로드 
#train_loader = DataLoader(dataset = train_set,batch_size=64,shuffle=True,num_workers=2,drop_last=True)
#test_loader = DataLoader(dataset = test_set,batch_size=128,shuffle=False,num_workers=2,drop_last=False)  
test_loader = DataLoader(dataset=test_set, batch_size=10, shuffle=False)
#Neural 신경망 만들기
class MNIPSneural(torch.nn.Module):
    def __init__(self, num_inputs, num_outputs):
        super().__init__()

        self.layers = torch.nn.Sequential(
            torch.nn.Flatten(),
            #첫번째 은닉층
            torch.nn.Linear(num_inputs,256),
            torch.nn.ReLU(),
            #두번째 은닉층
            torch.nn.Linear(256, 64),
            torch.nn.ReLU(),
            #세번째 은닉층
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            #네번째 은닉층
            torch.nn.Linear(32, num_outputs),
    )
    def forward(self, x):
        logits = self.layers(x)
        return logits

device = torch.device("cuda")     
model = MNIPSneural(784,10)
# model.to(device)
# optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
# num_epochs = 20

# for epoch in range(num_epochs):
#     model.train()
#     epoch_loss = 0.0
#     for batch_idx, (features, labels) in enumerate(train_loader):
#         #GPU에서 연산
#         features, labels = features.to(device), labels.to(device)
#         logits = model(features)
#         loss = F.cross_entropy(logits, labels)

#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
#         epoch_loss += loss.item()

#     #테스트용 로깅
#     #avg_loss = epoch_loss / len(train_loader)
#     #print(f"epoch: {epoch+1:03d}"
#     #      f"| 평균 훈련 손실: {avg_loss:.4f}")

# torch.save(model.state_dict(), "mnist.pt")

model.load_state_dict(torch.load("mnist.pt",weights_only=False),)
model.to(device)
model.eval()

correct = 0 
with torch.no_grad():
    for features, labels in test_loader:
        features, labels = features.to(device), labels.to(device)
        logits = model(features)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()

    print(f"테스트 정확도: {correct / len(test_set):.4f}({correct}/{len(test_set)})")
with torch.no_grad():
    X, y = test_set.tensors
    probs = torch.softmax(model(X.to(device)), dim=1)
    confs, preds = probs.max(dim=1)
    for path, l, p, c in zip(paths, y, preds, confs):
        mark = "O" if p.item() == l.item() else "X"
        print(f"{mark} {path}: 정답 {l.item()} / 예측 {p.item()} ({c.item():.1%})")
# 오답을 LLM이 확률 높게 틀린 순서대로 이미지 저장
# wrong = []
# with torch.no_grad():
#     for features, labels in test_loader:
#         features, labels = features.to(device), labels.to(device)
#         probs = torch.softmax(model(features), dim=1)
#         confs, preds = probs.max(dim=1)                  # 확신도, 예측값
#         for img, p, l, c in zip(features, preds, labels, confs):
#             if p != l:
#                 wrong.append((img.cpu(), p.item(), l.item(), c.item()))

# wrong.sort(key=lambda w: w[3], reverse=True)            # 확신도 높은 순으로 정렬

# fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
# for ax, (img, p, l, c) in zip(axes.flat, wrong[:16]):
#     ax.imshow(img[0], cmap="gray")
#     ax.set_title(f"y={l} p={p} ({c:.0%})", fontsize=8)
#     ax.axis("off")
# plt.tight_layout()
# plt.savefig("wrong.png")

