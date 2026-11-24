import re

filepath = "assets/the_verdict.txt"

with open(filepath, encoding="utf-8") as f:
    raw_text = f.read()
print("total number of the character: ", len(raw_text))
print(raw_text[:99])


txt = "hello, world. this, is a test."
result = re.split(r"(\s)", txt)
print(result)

new_result = re.split(r"([,.]\s)", txt)
print(new_result)

regx = r'([,.:;?_!"()\']--|\s)'

result_v2 = re.split(regx, txt)
result_v2 = [item.strip() for item in result_v2 if item.strip()]
print(result_v2)


# regex to get the words
preprocessed = re.split(regx, raw_text)
result_v3 = [item.strip() for item in preprocessed if item.strip()]
print(result_v3)

# creating a vocabulary before embedding (or vector)
all_words = sorted(set(result_v3))
voc_size = len(all_words)
print(voc_size)

vocab = {token: integer for integer, token in enumerate(all_words)}
for i, item in enumerate(vocab.items()):
    print(item)
    if i >= 50:
        break
