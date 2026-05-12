import gradio as gr
import requests
import os

def generate_image(prompt):
    token = os.environ.get("HF_TOKEN")
    if not token:
        return None, "Error: HF_TOKEN not set"
    
    r = requests.post(
        "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell",
        headers={"Authorization": f"Bearer {token}"},
        json={"inputs": prompt},
        timeout=60
    )
    
    if r.status_code != 200:
        return None, f"API Error: {r.status_code}"
    
    with open("output.png", "wb") as f:
        f.write(r.content)
    
    return "output.png", "Done!"

demo = gr.Interface(
    fn=generate_image,
    inputs=gr.Textbox(label="Enter your prompt"),
    outputs=[gr.Image(label="Generated Image"), gr.Textbox(label="Status")],
    title="AI Image Generator",
    description="Generate images using FLUX.1"
)

demo.launch()