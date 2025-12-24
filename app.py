from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import psycopg2


tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
model = GPT2LMHeadModel.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token
model.to("cpu")
model.eval()

app = FastAPI(title="DistilGPT2 API")

DATABASE_URL = "postgresql://postgres:msp1234@localhost:5432/distilgpt2"

class GenerateRequest(BaseModel):
    prompt: str
    max_length: int = 20
    temperature: float = 0.2

def get_conn():
    return psycopg2.connect(DATABASE_URL)

@app.post("/generate")
def generate_text(req: GenerateRequest):
    prompt = f"Question: {req.prompt}\nAnswer:"

    inputs = tokenizer.encode(prompt, return_tensors="pt")
    attention_mask = torch.ones_like(inputs)

    with torch.no_grad():
        outputs = model.generate(
            inputs,
            attention_mask=attention_mask,
            max_new_tokens=req.max_length,
            temperature=req.temperature,
            do_sample=True,
            top_k=40,
            top_p=0.9,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id,
        )

    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = full_text.split("Answer:")[-1].strip()

    try:
        conn = get_conn()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO generations (prompt, response) VALUES (%s, %s)",
            (req.prompt, response)
        )
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "prompt": req.prompt,
        "answer": response
    }

@app.get("/generations")
def get_generations(limit: int = 10):
    try:
        conn = get_conn()
        cur = conn.cursor()
        cur.execute(
            "SELECT id, prompt, response, created_at FROM generations ORDER BY id DESC LIMIT %s",
            (limit,)
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()
        
        results = []
        for row in rows:
            results.append({
                "id": row[0],
                "prompt": row[1],
                "response": row[2],
                "created_at": row[3] if len(row) > 3 else None
            })
        
        return {"total": len(results), "generations": results}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/generations/{id}")
def get_generation_by_id(id: int):
    try:
        conn = get_conn()
        cur = conn.cursor()
        cur.execute(
            "SELECT id, prompt, response, created_at FROM generations WHERE id = %s",
            (id,)
        )
        row = cur.fetchone()
        cur.close()
        conn.close()
        
        if row is None:
            raise HTTPException(status_code=404, detail="Generation not found")
        
        return {
            "id": row[0],
            "prompt": row[1],
            "response": row[2],
            "created_at": row[3] if len(row) > 3 else None
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
