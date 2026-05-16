from flask import Flask, request, jsonify, render_template
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

app = Flask(__name__)

print("Loading AI model...")

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)

print("AI ready!")


# 🧠 MEMORY SIMPLE (optional safe version)
chat_memory = []


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/chat', methods=['POST'])
def chat():

    global chat_memory

    data = request.get_json()
    user_input = data.get("message", "")

    if not user_input:
        return jsonify({"response": "Empty input received"})

    # simpan memory ringkas
    chat_memory.append(f"User: {user_input}")

    if len(chat_memory) > 8:
        chat_memory = chat_memory[-8:]

    context = "\n".join(chat_memory) + "\nAssistant:"

    try:
        inputs = tokenizer(context, return_tensors="pt")

        if torch.cuda.is_available():
            inputs = inputs.to("cuda")

        output = model.generate(
            **inputs,
            max_new_tokens=120,
            pad_token_id=tokenizer.eos_token_id
        )

        response = tokenizer.decode(
            output[0][inputs["input_ids"].shape[-1]:],
            skip_special_tokens=True
        )

        chat_memory.append(f"Assistant: {response}")

        return jsonify({"response": response})

    except Exception as e:
        return jsonify({"response": f"Error: {str(e)}"})


if __name__ == '__main__':
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)