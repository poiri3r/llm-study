import re

with open("Sherlock.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
processed = re.split(r"""([,.:;?+!"()']|--|\s)""", raw_text)
processed = [item.strip() for item in processed if item.strip()]

vocab = sorted(set(processed))
vocab.extend(["<|endoftext|>", "<|unk|>"])
vocab = {token:idx for idx, token in enumerate(vocab)}

class Tokenizer:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i:s for s,i in vocab.items()}

    def encode(self, text):
        processed = re.split(r"""([,.:;?+!"()']|--|\s)""", text)
        processed = [item.strip() for item in processed if item.strip()]
        processed = [item if item in self.str_to_int else "<|unk|>" for item in processed]
        ids = [self.str_to_int[s] for s in processed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text

tokenizer = Tokenizer(vocab)

text = "dustin poiri3r is a good man"
print(tokenizer.encode(text))
print(tokenizer.decode(tokenizer.encode(text)))