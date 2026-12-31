import torch
import torch.nn.functional as F
from torch.autograd import grad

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
    
if __name__ == "__main__":
   torch.manual_seed(123)
   model = NeuralNetwork(50,3)
   X = torch.rand((1,50))
   
   with torch.no_grad():
      out = torch.softmax(model(X), dim=1)
   print(out)
