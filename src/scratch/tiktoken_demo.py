from importlib.metadata import version

import tiktoken

print("tiktoken version: ", version("tiktoken"))

tokenizer = tiktoken.get_encoding("gpt2")
txt = "hello, do you like tea? <|endoftext|> In the sunlit terracesof someunknownPlace"
integers = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
print(integers)

strings = tokenizer.decode(integers)
print(strings)

file = "assets/the_verdict.txt"
with open(file, encoding="utf-8") as f:
    raw_text = f.read()
enc_text = tokenizer.encode(raw_text)
print(len(enc_text))
