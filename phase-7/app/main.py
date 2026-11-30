from .inference_engine import AcousticModelProcessor
from .audio_utils import MelSpectrogram

from fastapi import FastAPI, WebSocket, Request, WebSocketDisconnect, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import asyncio
import boto3
from botocore.exceptions import ClientError
from botocore.config import Config

import numpy as np

import json
import logging
from pathlib import Path

from contextlib import asynccontextmanager

import os
import uuid
import time
import math
import base64

# Identify Base Directory
BASE_DIR = Path(__file__).resolve().parent

# env varibale to flag debugging and save a dump of the calculated spectrogram; setting to 1, true or yes will deliver outputs in app/models/ which can be comapred using compare_pipelines.py
DEBUG_SPEC_DUMP = os.environ.get("DEBUG_SPEC_DUMP", "").lower() in ("1", "true", "yes")

# Identify src directory for static files, which are used when running locally
static_dir = BASE_DIR.parent / "src"

# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format= '%(asctime)s - %(name)s %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# --- ONNX model path ---
T60_MODEL_PATH = BASE_DIR / "models" / "t60_bape_2025-11-18_17-40-57.onnx"
C50_MODEL_PATH = BASE_DIR / "models" / "c50_bape_2025-11-18_19-33-41.onnx"

# --- Live spectrogram encoding ---
# the standardized spectrogram is displayed in the range [-SPEC_DISPLAY_RANGE, +SPEC_DISPLAY_RANGE]; values outside are clipped
# this must match the colour mapping of the cold-path spectrogram in src/app.js (renderSpectrogram)
SPEC_DISPLAY_RANGE = 3.0

def encode_spectrogram_u8(spec: np.ndarray) -> dict:
    """Quantize a standardized spectrogram to uint8 display intensities and base64-encode it.

    Sending the full [16, 2001] model input as JSON floats would cost ~700 KB per message (every 200 ms);
    as uint8/base64 it is ~43 KB. The quantization is the same mapping the client uses for display, so no visible information is lost.
    Bytes are row-major (C order): index = bin * n_frames + frame.
    """
    spec = np.nan_to_num(spec, nan=0.0, posinf=SPEC_DISPLAY_RANGE, neginf=-SPEC_DISPLAY_RANGE)
    scaled = np.floor((spec + SPEC_DISPLAY_RANGE) / (2 * SPEC_DISPLAY_RANGE) * 255)
    spec_u8 = np.ascontiguousarray(np.clip(scaled, 0, 255).astype(np.uint8))
    return {
        "shape": list(spec_u8.shape),
        "b64": base64.b64encode(spec_u8.tobytes()).decode("ascii"),
    }

# contextlib.asynccontextmanager used witht the lifespan parameter is recommended for defining app startup and shutdown in FastAPI

# the @asynccontextmanager decorator creates an asynchronous context manager
# it expects an asynchronous function which yields exactly one value
# the code before `yield` is run at startup, the code after at shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    
    # AT STARTUP: initialize processor and melspec_processor 
    logger.info("BAPE app starting up…")
    # initialize model and melspec preprocessor
    app.state.t60_processor = AcousticModelProcessor(T60_MODEL_PATH)
    logger.info("AcousticModelProcessor for T60 params initialized as t60_processor.")
    app.state.c50_processor = AcousticModelProcessor(C50_MODEL_PATH)
    logger.info("AcousticModelProcessor for C50 params initialized as processor.")
    app.state.melspec_preprocessor = MelSpectrogram(
    sr=16000, 
    n_fft=64, 
    hop_size=32, 
    n_mels=16, 
    fmin=20, 
    fmax=8000, 
    power=2.0, 
    log_mag=True,
    trunc=2001
    )
    logger.info("MelSpectrogram initialized as melspec_preprocessor.")

    yield

    logger.info("BAPE app shutting down…")
    # AT SHUTDOWN: Clean up the ML models and release the resources
    app.state.t60_processor = None
    logger.info("CLEANUP: T60 processor set to None.")
    # AT SHUTDOWN: Clean up the ML models and release the resources
    app.state.c50_processor = None
    logger.info("CLEANUP: C50 processor set to None.")
    app.state.melspec_preprocessor = None
    logger.info("CLEANUP: melspec_preprocessor set to None.")
    
app = FastAPI(lifespan=lifespan)


#API ENDPOINTS
#HEALTHCHECK ENDPOINT
@app.get("/health")
def health_check(request: Request):
    """Healthcheck endpoint."""
    t60_processor = request.app.state.t60_processor
    c50_processor = request.app.state.c50_processor
    return {
        "status": "ok",
        "t60_model_loaded": t60_processor is not None,
        "c50_model_loaded": c50_processor is not None
        }

# DEFAULT ENDPOINT
@app.get("/")
async def get():
    return FileResponse( BASE_DIR / ".."  / "src" / "index.html")

@app.get("/processor.js")
async def get_processor():
    return FileResponse( BASE_DIR / ".." / "src" / "processor.js")

# establish websocket connection
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await websocket.accept()
    logger.info("Client connected via WebSocket.")
    
    # retrieve processor instances from asynccontextmanager / app.state
    t60_processor = websocket.app.state.t60_processor
    c50_processor = websocket.app.state.c50_processor
    melspec_preprocessor = websocket.app.state.melspec_preprocessor

    # initialize rolling audio buffer
    audio_buffer = np.array([], dtype=np.float32)

    # initialize in-memory list of accumulated spectrograms
    accumulated_spec = []

    try:
        while True:
            # receive binary data from frontend websocket endpoint
            raw_bytes = await websocket.receive_bytes()

            # convert bytes to float32 np array
            converted_data = np.frombuffer(raw_bytes, dtype=np.float32)
            
            # concatenate converted_data (spliced in index.html's startRecording function) to rolling audio_buffer
            audio_buffer = np.concatenate((audio_buffer, converted_data))
            
            # append 
            #check if buffer has enough data for 4 seconds (required by onnx model)
            if len(audio_buffer) >= 64000:
                
                # Initialize inference loop
                ws_session_id = str(uuid.uuid4())
                logger.info("%s samples available.", len(audio_buffer))
                logger.info("ws_session_id: %s", ws_session_id)
                
                spectrogram_chunk = melspec_preprocessor(audio_buffer) # shape [16, 2001]

                # calculate mean and standard
                mean = spectrogram_chunk.mean()
                std = spectrogram_chunk.std()
                # standardize spectrogram tensor
                standardized_spectrogram = (spectrogram_chunk - mean) / (std + 1e-12)  

                # debugging spec dump: keep only the newest 100 frames (100 frames * 32 (hop size) = 3200 samples or 200ms) per stride, so the concatenated dump is comparable to the cold-path spectrogram (see compare_pipelines.py)
                if DEBUG_SPEC_DUMP:
                    accumulated_spec.append(standardized_spectrogram[:,-100:])

                # live display: send the entire 4 s window the model sees, quantized to uint8 and base64-encoded
                spectrogram_window = encode_spectrogram_u8(standardized_spectrogram)

                # reshape to 4D nparray, add dimensions at 0 and 1 -> shape [1,1,16,2000]
                onnx_input_spectrogram = np.expand_dims(standardized_spectrogram, axis=(0,1))

                # INITIALIZE CONCURRENT INFERENCE THREADS
                t60_inference = asyncio.to_thread(t60_processor.run_inference, onnx_input_spectrogram)
                c50_inference = asyncio.to_thread(c50_processor.run_inference, onnx_input_spectrogram)

                # RUN AND TIME CONCURRENT INFERENCE THREADS
                start_time = time.perf_counter() # performance measure; can be commented out in prod
                t60_results, c50_results = await asyncio.gather(t60_inference, c50_inference)
                inference_time_ms = round((time.perf_counter() - start_time)*1000, 2) # performance measure; can be commented out in prod

                # onnx model returns a list of 3 np arrays, which need to be converted to standard python lists so we can send them as a JSON
                response_json = {
                    "t60_bapes": {
                        "latents": t60_results["latents"].tolist(),
                        "params": t60_results["params"].tolist(),
                        "quantiles": t60_results["quantiles"].tolist()
                    },
                    "c50_bapes": {
                        "latents": c50_results["latents"].tolist(),
                        "params": c50_results["params"].tolist(),
                        "quantiles": c50_results["quantiles"].tolist()
                    },
                    "spectrogram_window": spectrogram_window,
                    "inference_time_ms": inference_time_ms
                }
                
                # Log session data
                log_data = {
                    "event": "inference_complete",
                    "ws_session_id": ws_session_id,
                    "inference_time_ms": inference_time_ms,
                    "shape": onnx_input_spectrogram.shape,
                    "t60_estimate_1khz_sample": t60_results["params"].tolist()[0][0],
                    "c50_estimate_1khz_sample": c50_results["params"].tolist()[0][0]
                }

                logger.info(json.dumps(log_data))

                # strips non-finite floats, which json.dumps allows but browsers' JSON.parse rejects; before, an uncaught NaN silently killed the whole WS message
                def _sanitize(obj):
                    if isinstance(obj, float):
                        return obj if math.isfinite(obj) else None
                    if isinstance(obj, list):
                        return [_sanitize(x) for x in obj]
                    if isinstance(obj, dict):
                        return {k: _sanitize(v) for k, v in obj.items()}
                    return obj

                # send results to client
                await websocket.send_json(_sanitize(response_json))

                # slice buffer by 3200 samples (0.2 seconds), remaining 3.8 seconds will be concatenated with new input when available // decreased stride vs phase 6
                audio_buffer = audio_buffer[-60800:]
    
    except WebSocketDisconnect:
        logger.info("Client disconnected cleanly.")

    except Exception as e:
        logger.exception("Error in Websocket connection: %s", e)

    finally:
        if DEBUG_SPEC_DUMP and len(accumulated_spec) > 0:
            spec_hot = np.concatenate(accumulated_spec, axis=1) #stack on second dimension; shape is (nmels, time) or (16,100)
            np.save(BASE_DIR / "models" / "npy-dumps" / f"spec_hot_{session_id}.npy", spec_hot)

@app.get("/api/presigned-urls")
# create presigned URLs
def create_presigned_urls(
    session_id: str,
    expiration=300
):
    """Generate a presigned URL to share an S3 object
    :param expiration: Time in seconds for the presigned URL to remain valid
    :return: JSON response containing upload URL as string and upload file name. If error, returns None.
    """
    
    BUCKET_NAME = os.environ.get("APP_DATA_BUCKET_NAME")
    REGION_NAME = os.environ.get("AWS_REGION")

    s3_client=boto3.client(
        's3',
        region_name=REGION_NAME,
        config=Config(
            signature_version='s3v4',
            s3={'addressing_style': 'virtual'},
            )
        )
    
    try:

        upload_url = s3_client.generate_presigned_url(
            ClientMethod='put_object',
            Params={
                "Bucket":BUCKET_NAME,
                "Key":f"uploads/{session_id}.wav"
            },
            ExpiresIn=expiration
        )

        wav_download_url = s3_client.generate_presigned_url(
            ClientMethod='get_object',
            Params={
                "Bucket": BUCKET_NAME,
                "Key": f"processed/{session_id}.wav"
            },
            ExpiresIn=expiration
        )

        spec_download_url = s3_client.generate_presigned_url(
            ClientMethod='get_object',
            Params={
                "Bucket": BUCKET_NAME,
                "Key": f"spectrograms/{session_id}.json"
            },
            ExpiresIn=expiration
        )

        presigned_url_response_json = {
            "session_id": session_id,
            "upload_url": upload_url,
            "upload_object_key": f"uploads/{session_id}.wav",
            "wav_download_url": wav_download_url,
            "wav_download_key": f"processed/{session_id}",
            "spec_download_url": spec_download_url,
            "spec_download_key": f"spectrograms/{session_id}.json"  
        }

        return presigned_url_response_json
    
    # handle boto3 errors
    except ClientError as e:
        logging.error("boto3 error: %s:", e)
    
    # handle general errors
    except Exception as e:
        logger.error("URL generation failed: %s", e)
        raise HTTPException(status_code=500, detail="S3 presigned URL generation failed.")


# check if app is run locally or on cloud, either mount from local static directory or skip and serve frontend from CloudFront / S3
if static_dir.exists() and static_dir.is_dir():
    # Mount the static directory containing index.html and processor.js
    app.mount("/", StaticFiles(directory= static_dir , html=True), name="static")
    logger.info("/src directory found. Running in Local Dev Mode.")
else: 
    logger.info("Static directory '/src' not found. Skipping static mount (Cloud Production Mode).")

# condition only true if script is run as entry point / locally
if __name__ == "__main__":
    # fall back to local address 127.0.0.1:8000
    host = os.environ.get("UVICORN_HOST", "127.0.0.1")
    port = int(os.environ.get("UVICORN_PORT", "8000"))
    logger.info("Launching Uvicorn on %s:%s", host, port)
    
    uvicorn.run(
        "app.main:app", 
        host=host, 
        port=port
    )
