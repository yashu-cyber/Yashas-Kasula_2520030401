import os
import torch
import json
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from evalkit import EvalKit

app = FastAPI(title="Week 11 - Sampling Strategies")

# Initialize model on startup
eval_kit = None

@app.on_event("startup")
def startup_event():
    global eval_kit
    eval_kit = EvalKit()

@app.get("/")
def read_root():
    with open('/content/Week 11/static/index.html', 'r') as f:
        return HTMLResponse(content=f.read())

@app.get("/questions")
def get_questions():
    try:
        with open('/content/Week 11/golden.json', 'r') as f:
            data = json.load(f)
        return data
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/generate")
async def generate(request: Request):
    try:
        body = await request.json()
        prompt = body.get("prompt", "")
        temp = body.get("temperature", 1.0)
        top_k = body.get("top_k", 50)
        top_p = body.get("top_p", 1.0)
        do_sample = body.get("do_sample", True)
        seed = body.get("seed", 42)
        
        response = eval_kit.generate_response(
            prompt=prompt,
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            do_sample=do_sample,
            seed=seed
        )
        return {"response": response}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/next_token")
async def next_token(request: Request):
    try:
        body = await request.json()
        prompt = body.get("prompt", "")
        # Standard next token prediction for exploration purposes
        inputs = eval_kit.tokenizer(prompt, return_tensors="pt").to(eval_kit.device)
        with torch.no_grad():
            outputs = eval_kit.model(**inputs)
            logits = outputs.logits[0, -1, :]
            probs = torch.softmax(logits, dim=-1)
            top_probs, top_ids = torch.topk(probs, 5)
            
            top_tokens = []
            for p, idx in zip(top_probs, top_ids):
                top_tokens.append({
                    "token": eval_kit.tokenizer.decode([idx]),
                    "probability": float(p)
                })
        return {"next_tokens": top_tokens}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})