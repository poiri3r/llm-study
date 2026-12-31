from importlib.metadata import version
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

text = ("hello my name is poiri3r <|endoftext|> he ga na da ra")
integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
print(integers)

strings = tokenizer.decode(integers)
print(strings)