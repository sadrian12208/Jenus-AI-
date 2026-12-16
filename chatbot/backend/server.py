"""
Jenus AI - FastAPI Chatbot Backend (Phase 7)
Serves the cleaned Jenus Chat UI (chatbot/frontend/index.html) and provides
modular inference endpoints supporting:
1. Local trained JenusForCausalLM checkpoint
2. Remote Google Colab GPU inference tunnel URL
3. Honest UI/API test mode when no trained checkpoint is present yet
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, AsyncGenerator

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from chatbot.backend.memory import ChatMemoryStore  # noqa: E402
from chatbot.configuration.identity import JenusIdentity  # noqa: E402


FRONTEND_DIR = PROJECT_ROOT / "chatbot" / "frontend"
IDENTITY_PATH = PROJECT_ROOT / "chatbot" / "configuration" / "identity.yaml"
DB_PATH = PROJECT_ROOT / "chatbot" / "data" / "memory.db"

app = FastAPI(title="Jenus AI Chatbot API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

identity = JenusIdentity.from_yaml(IDENTITY_PATH) if IDENTITY_PATH.exists() else JenusIdentity()
memory_store = ChatMemoryStore(DB_PATH)

_loaded_model = None
_loaded_tokenizer = None


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = "default"
    temperature: float | None = None
    max_new_tokens: int | None = None
    max_context_length: int | None = None
    use_rag: bool = False


class IdentityUpdateRequest(BaseModel):
    system_instructions: str | None = None
    temperature: float | None = None
    max_new_tokens: int | None = None
    max_context_length: int | None = None
    colab_inference_url: str | None = None


def _try_load_local_model() -> tuple[Any, Any, str]:
    global _loaded_model, _loaded_tokenizer
    if _loaded_model is not None and _loaded_tokenizer is not None:
        return _loaded_model, _loaded_tokenizer, "local_checkpoint"

    ckpt_dir = PROJECT_ROOT / identity.checkpoint_dir
    tok_path = PROJECT_ROOT / identity.tokenizer_path
    if (ckpt_dir / "model.pt").exists() and tok_path.exists():
        from data_pipeline.tokenizer_trainer import JenusBPEWrapper
        from models.jenus_model import JenusForCausalLM

        _loaded_tokenizer = JenusBPEWrapper(tok_path)
        _loaded_model = JenusForCausalLM.load_checkpoint(ckpt_dir, map_location="cpu")
        _loaded_model.eval()
        return _loaded_model, _loaded_tokenizer, "local_checkpoint"
    return None, None, "test_mode"


def _generate_reply(req: ChatRequest) -> dict[str, Any]:
    t0 = time.time()
    history = memory_store.get_history(req.session_id, limit=20)
    prompt = identity.build_prompt(req.message, history=history)

    temp = req.temperature if req.temperature is not None else identity.temperature
    max_tokens = req.max_new_tokens if req.max_new_tokens is not None else identity.max_new_tokens

    model, tok, mode = _try_load_local_model()
    if model is not None and tok is not None:
        ids = tok.encode(prompt, add_eos=False)
        max_ctx = req.max_context_length or identity.max_context_length
        ids = ids[-max_ctx:]
        inp = torch.tensor([ids], dtype=torch.long)
        out = model.generate(
            inp,
            max_new_tokens=max_tokens,
            temperature=temp,
            top_k=identity.top_k,
            eos_token_id=tok.eos_id,
        )
        new_ids = out[0, len(ids) :].tolist()
        reply_text = tok.decode(new_ids, skip_special_tokens=True).strip()
        prompt_tokens = len(ids)
        completion_tokens = len(new_ids)
    else:
        reply_text = (
            f"[{identity.name} ({identity.powered_by}) — UI/API Test Mode]\n"
            f"No trained Jenus-280M checkpoint found at `{identity.checkpoint_dir}` yet.\n"
            f"Once you run Pretraining & SFT in Colab and place/link the checkpoint, "
            f"I will respond using your trained model weights.\n"
            f"(Received: {req.message})"
        )
        prompt_tokens = len(prompt.split())
        completion_tokens = len(reply_text.split())

    memory_store.add_message(req.session_id, "user", req.message)
    memory_store.add_message(req.session_id, "assistant", reply_text)
    latency_ms = round((time.time() - t0) * 1000, 2)

    return {
        "reply": reply_text,
        "session_id": req.session_id,
        "mode": mode,
        "model": identity.name,
        "powered_by": identity.powered_by,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "latency_ms": latency_ms,
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    _, _, mode = _try_load_local_model()
    return {
        "status": "ok",
        "model": identity.name,
        "powered_by": identity.powered_by,
        "inference_mode": mode,
        "cuda_available": torch.cuda.is_available(),
    }


@app.get("/api/identity")
def get_identity() -> dict[str, Any]:
    return identity.to_dict()


@app.post("/api/identity")
def update_identity(payload: IdentityUpdateRequest) -> dict[str, Any]:
    if payload.system_instructions is not None:
        identity.system_instructions = payload.system_instructions
    if payload.temperature is not None:
        identity.temperature = payload.temperature
    if payload.max_new_tokens is not None:
        identity.max_new_tokens = payload.max_new_tokens
    if payload.max_context_length is not None:
        identity.max_context_length = payload.max_context_length
    if payload.colab_inference_url is not None:
        identity.colab_inference_url = payload.colab_inference_url
    return identity.to_dict()


@app.get("/api/conversations")
def list_conversations() -> dict[str, Any]:
    return {"sessions": memory_store.list_sessions()}


@app.get("/api/conversations/{session_id}")
def get_conversation(session_id: str) -> dict[str, Any]:
    return {"session_id": session_id, "messages": memory_store.get_history(session_id)}


@app.delete("/api/conversations/{session_id}")
def delete_conversation(session_id: str) -> dict[str, Any]:
    deleted = memory_store.delete_session(session_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"deleted_messages": deleted, "session_id": session_id}


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    return _generate_reply(req)


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    result = _generate_reply(req)

    async def event_gen() -> AsyncGenerator[str, None]:
        words = result["reply"].split(" ")
        for idx, word in enumerate(words):
            chunk = word + (" " if idx < len(words) - 1 else "")
            yield f"data: {json.dumps({'token': chunk})}\n\n"
        yield f"data: {json.dumps({'done': True, 'usage': result['usage'], 'latency_ms': result['latency_ms'], 'mode': result['mode']})}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.get("/")
def serve_ui() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(index_file)


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
