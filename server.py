import asyncio
import os
from typing import AsyncIterator, Dict, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field


VOICE_SERVER_BASE_URL = os.getenv("VOICE_SERVER_BASE_URL", "http://localhost:80")
VOICE_ENDPOINT = VOICE_SERVER_BASE_URL + "/voice"
REQUEST_TIMEOUT = 60


class VoiceRequest(BaseModel):
    model_name: str = Field(..., description="Voice ID.")
    text: str = Field(..., min_length=1, description="Text to synthesize.")
    lang_code: str = Field(..., description="Language code: jp/en/zh.")
    is_streaming: bool = Field(False, description="Return audio as stream if true.")


app = FastAPI(title="Voice Proxy API")

def _build_forward_params(payload: VoiceRequest) -> Dict[str, str]:
    """Translate incoming payload to voice api query params."""
    language = None
    if payload.lang_code == "jp":
        language = "JP"
    elif payload.lang_code == "en":
        language = "EN"
    elif payload.lang_code == "zh":
        language = "ZH"
    else:
        raise HTTPException(status_code=400, detail="Unsupported lang_code")

    params: Dict[str, str] = {
        "text": payload.text,
        "language": language,
        "model_name": payload.model_name,
        "is_streaming": str(payload.is_streaming).lower(),
    }
    return params


async def _raise_for_status(resp: httpx.Response) -> None:
    if resp.status_code < 400:
        return
    message: Optional[str]
    try:
        message = resp.json()
    except Exception:
        try:
            message = resp.text
        except Exception:
            message = None
    raise HTTPException(
        status_code=resp.status_code,
        detail=message or f"Upstream error {resp.status_code}",
    )


async def _stream_bytes(resp: httpx.Response) -> AsyncIterator[bytes]:
    async for chunk in resp.aiter_bytes():
        if chunk:
            yield chunk


@app.post("/voice")
async def proxy_voice(payload: VoiceRequest):
    params = _build_forward_params(payload)

    timeout = httpx.Timeout(None, connect=30.0) if payload.is_streaming else REQUEST_TIMEOUT

    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        if payload.is_streaming:
            async with client.stream("POST", VOICE_ENDPOINT, params=params) as resp:
                await _raise_for_status(resp)
                media_type = resp.headers.get("content-type", "application/octet-stream")
                return StreamingResponse(_stream_bytes(resp), media_type=media_type)

        resp = await client.post(VOICE_ENDPOINT, params=params)
        await _raise_for_status(resp)
        media_type = resp.headers.get("content-type", "application/octet-stream")
        return Response(content=resp.content, media_type=media_type)


@app.get("/health")
async def health():
    return {"status": "ok"}


def _run() -> None:
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    reload = os.getenv("UVICORN_RELOAD", "").lower() == "true"
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=reload)


if __name__ == "__main__":
    try:
        _run()
    except RuntimeError:
        loop = asyncio.get_event_loop()
        loop.create_task(asyncio.to_thread(_run))
