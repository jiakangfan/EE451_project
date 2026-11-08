import asyncio, json
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI()

@app.get("/health")
async def health():
    return {"ok": True}

@app.post("/v1/completions")           #receving request
async def completions(request: Request):   #whenever there's request send to this address, run this function.
    body = await request.json()
    prompt = body["prompt"]
    max_tokens = body["max_tokens"]

    async def generate():
        n_tokens = len(prompt) / 4      #pretend prefill
        await asyncio.sleep(0.05 + n_tokens * 0.000035)      # 0.05 + n_tokens * 0.000035
        for i in range(max_tokens):     #pretend decode
            await asyncio.sleep(0.01)
            chunk = {"choices": [{"text": f" tok{i}"}]}
            yield "data: " + json.dumps(chunk) + "\n\n"                 # "data: " + json.dumps(chunk) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
