# realtime_transcriber.py
import asyncio, json, base64
from typing import Optional, Callable
import websockets


class RealTimeTranscriber:
    """
    - send(pcm16_chunk): push 16kHz mono PCM16 bytes (any chunk size)
    - commit(): finalize the current utterance (use when use_server_vad=False)
    - receive(on_partial, on_final): read transcript events forever
    - close(): close WS

    Choose your STT engine at construction:
      stt_model ∈ {"gpt-4o-mini-transcribe", "gpt-4o-transcribe", "whisper-1"}
    """

    def __init__(
        self,
        api_key: str,
        *,
        stt_model: str = "gpt-4o-mini-transcribe",
        session_model: str = "gpt-4o-realtime-preview",
        use_server_vad: bool = True,
        vad_threshold: float = 0.5,
        vad_silence_ms: int = 250,
        url: Optional[str] = None,
        ping_interval: int = 20,
        ping_timeout: int = 20,
    ):
        self.api_key = api_key
        self.stt_model = stt_model
        self.session_model = session_model
        self.use_server_vad = use_server_vad
        self.vad_threshold = vad_threshold
        self.vad_silence_ms = vad_silence_ms
        self.url = url or f"wss://api.openai.com/v1/realtime?model={session_model}"
        self.ping_interval = ping_interval
        self.ping_timeout = ping_timeout

        self._ws: Optional[websockets.WebSocketClientProtocol] = None

    # ------------------ public API ------------------

    async def connect(self) -> None:
        """Open the Realtime WebSocket and configure the session for transcription."""
        if self._ws:
            return

        self._ws = await websockets.connect(
            self.url,
            extra_headers={
                "Authorization": f"Bearer {self.api_key}",
                "OpenAI-Beta": "realtime=v1",
            },
            ping_interval=self.ping_interval,
            ping_timeout=self.ping_timeout,
            max_size=None,
        )

        # Build session.update payload:
        session_cfg = {
            "input_audio_format": "pcm16",
            "input_audio_transcription": {"model": self.stt_model},
        }
        if self.use_server_vad:
            session_cfg["turn_detection"] = {
                "type": "server_vad",
                "threshold": float(self.vad_threshold),
                "silence_duration_ms": int(self.vad_silence_ms),
            }
        else:
            # Disable VAD so YOU control boundaries via commit()
            session_cfg["turn_detection"] = None

        await self._send_json({"type": "session.update", "session": session_cfg})

    async def send(self, pcm16_chunk: bytes) -> None:
        """Append raw PCM16 audio to the server's input buffer."""
        self._ensure_connected()
        await self._send_json({
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(pcm16_chunk).decode("utf-8"),
        })

    async def commit(self) -> None:
        """Finalize the current buffer as one utterance (only needed if use_server_vad=False)."""
        self._ensure_connected()
        await self._send_json({"type": "input_audio_buffer.commit"})

    async def receive(
        self,
        on_partial: Optional[Callable[[str], None]] = None,
        on_final: Optional[Callable[[str, dict], None]] = None,
    ) -> None:
        """
        Listen for transcript events until cancelled.
          - Calls on_partial(text) for incremental deltas
          - Calls on_final(full_text, raw_event) when an utterance is completed
        """
        self._ensure_connected()
        partial = []
        try:
            while True:
                raw = await self._ws.recv()
                data = json.loads(raw if isinstance(raw, (bytes, bytearray)) else raw)
                etype = data.get("type", "")

                # Finals (names vary slightly across releases)
                if etype.endswith("audio_transcription.completed") or etype.endswith("input_audio_transcription.completed"):
                    text = data.get("transcript") or data.get("text") or ""
                    if text and on_final:
                        on_final(text, data)
                    partial.clear()
                    continue

                # Deltas (incremental tokens)
                if etype.endswith(".delta"):
                    token = data.get("delta") or data.get("text_delta") or ""
                    if token and on_partial:
                        partial.append(token)
                        on_partial("".join(partial))
                    continue

                if etype == "error" and on_final:
                    on_final(f"[ERROR] {data}", data)
        except asyncio.CancelledError:
            pass

    async def close(self) -> None:
        """Close the socket."""
        if self._ws:
            try:
                await self._ws.close()
            finally:
                self._ws = None

    # ------------------ internals ------------------

    def _ensure_connected(self) -> None:
        if not self._ws:
            raise RuntimeError("Not connected. Call connect() first.")

    async def _send_json(self, payload: dict) -> None:
        assert self._ws is not None
        await self._ws.send(json.dumps(payload))
