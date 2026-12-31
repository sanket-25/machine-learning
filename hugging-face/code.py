from transformers import pipeline

generator = pipeline("text-generation", model="openai-community/gpt2")

result = generator("345 + 12 = ", max_new_tokens=1, do_sample=True)

print(result[0]["generated_text"])
