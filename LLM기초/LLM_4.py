import torch

#저장할 때와 같은 구조의 클래스를 다시 정의해야 함
class NeuralNetwork(torch.nn.Module):
    def __init__(self, num_inputs, num_outputs):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(num_inputs,30),
            torch.nn.ReLU(),
            torch.nn.Linear(30,20),
            torch.nn.ReLU(),
            torch.nn.Linear(20, num_outputs),
        )
    def forward(self, x):
        return self.layers(x)

if __name__ == "__main__":
    model = NeuralNetwork(num_inputs=2, num_outputs=2)
    device = torch.device("cuda")
    model.to(device)

    #저장된 model.pt에서 가중치 load
    model.load_state_dict(torch.load("model.pt", weights_only=True))
    model.eval()

    X_test = torch.tensor([
        [-0.8, 2.8],
        [2.6, -1.6],
    ])
    y_test = torch.tensor([0,1])

    with torch.no_grad():
        logits = model(X_test)
        preds = torch.argmax(logits, dim=1)

    print("logits:\n",logits)
    print(torch.softmax(logits, dim=1))
    print("예측:", preds.tolist())
    print("정답:", y_test.tolist())
    print("맞힌 개수:", (preds == y_test).sum().item(), "/", len(y_test))    