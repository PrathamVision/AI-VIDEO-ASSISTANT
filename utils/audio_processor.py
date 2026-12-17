import os
import yt_dlp
from pydub import AudioSegment

# Absolute path (project root / downloads) so it works from any launch folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOWNLOAD_DIR = os.path.join(BASE_DIR, "downloads")
os.makedirs(DOWNLOAD_DIR, exist_ok=True)


def download_youtube_audio(url: str) -> str:
    """Download a YouTube video's audio as 16 kHz mono WAV and return its path.

    Optional .env settings if YouTube answers HTTP 403:
        YT_COOKIES_BROWSER=firefox     # or chrome / edge / brave
        YT_COOKIES_FILE=C:\\path\\to\\cookies.txt
    """
    output_path = os.path.join(DOWNLOAD_DIR, "%(title).150s.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        # Whisper and Sarvam both work best with 16 kHz mono; also keeps files small
        "postprocessor_args": {"extractaudio": ["-ar", "16000", "-ac", "1"]},
        # Lets yt-dlp fetch the script that solves YouTube's JS challenge
        # (it needs Deno installed: winget install DenoLand.Deno)
        "remote_components": ["ejs:github"],
        "quiet": True,
        "noprogress": True,
        "retries": 5,
        "fragment_retries": 5,
    }

    cookies_browser = os.getenv("YT_COOKIES_BROWSER")
    cookies_file = os.getenv("YT_COOKIES_FILE")
    if cookies_file:
        ydl_opts["cookiefile"] = cookies_file
    elif cookies_browser:
        ydl_opts["cookiesfrombrowser"] = (cookies_browser.lower(),)

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            downloaded = ydl.prepare_filename(info)
    except yt_dlp.utils.DownloadError as e:
        raise RuntimeError(
            f"YouTube download failed: {e}\n"
            "Fixes to try: 1) uv pip install -U \"yt-dlp[default]\"  "
            "2) winget install DenoLand.Deno (then restart VS Code)  "
            "3) set YT_COOKIES_BROWSER=firefox in .env  "
            "4) or download the audio yourself and pass the file path instead."
        ) from e

    # The extractor swaps the extension to .wav; don't rely on .webm/.m4a only
    wav_path = os.path.splitext(downloaded)[0] + ".wav"
    if not os.path.exists(wav_path):
        raise FileNotFoundError(f"Expected WAV not found after download: {wav_path}")
    return wav_path


def convert_to_wav(input_path: str) -> str:
    """Convert any audio/video file to 16 kHz mono WAV using pydub (needs FFmpeg)."""
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(output_path, format="wav")
    return output_path


def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> list:
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunk_minutes * 60 * 1000

    chunks = []
    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start: start + chunk_ms]
        chunk_path = f"{wav_path}_chunk_{i}.wav"
        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)

    return chunks


def process_input(source: str) -> list:
    # "Copy as path" in Windows adds quotes, so strip them
    source = source.strip().strip('"').strip("'")

    if source.startswith("http://") or source.startswith("https://"):
        print("Detected YouTube URL. Downloading audio...")
        wav_path = download_youtube_audio(source)
    else:
        if not os.path.isfile(source):
            raise FileNotFoundError(f"File not found: {source}")
        print("Detected local file. Converting to WAV...")
        wav_path = convert_to_wav(source)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready — {len(chunks)} chunk(s) created.")
    return chunks
