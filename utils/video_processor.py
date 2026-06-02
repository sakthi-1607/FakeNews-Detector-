import cv2
import os
# import moviepy.editor as mp
from moviepy.video.io.VideoFileClip import VideoFileClip
from moviepy.audio.io.AudioFileClip import AudioFileClip
import requests # For Whisper API

class VideoProcessor:
    def __init__(self, upload_folder, whisper_api_key=None):
        self.upload_folder = upload_folder
        self.whisper_api_key = whisper_api_key

    def extract_frames(self, video_path, frames_dir="frames", interval=2):
        """Extracts frames from video at specified interval."""
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        output_dir = os.path.join(self.upload_folder, frames_dir, video_name)
        os.makedirs(output_dir, exist_ok=True)

        vidcap = cv2.VideoCapture(video_path)
        fps = vidcap.get(cv2.CAP_PROP_FPS)
        frame_count = 0
        success, image = vidcap.read()
        frame_paths = []

        while success:
            if frame_count % (int(fps) * interval) == 0:
                frame_filename = os.path.join(output_dir, f"frame_{frame_count:05d}.jpg")
                cv2.imwrite(frame_filename, image)
                frame_paths.append(frame_filename)
            success, image = vidcap.read()
            frame_count += 1
        vidcap.release()
        return frame_paths

    def extract_audio(self, video_path, audio_filename="audio.mp3"):
        """Extracts audio from video."""
        video_clip = VideoFileClip(video_path)
        audio_path = os.path.join(self.upload_folder, audio_filename)
        video_clip.audio.write_audiofile(audio_path)
        video_clip.close()
        return audio_path

    def transcribe_audio(self, audio_path):
        """Transcribes audio using OpenAI Whisper API."""
        if not self.whisper_api_key:
            return "Whisper API key not configured."

        headers = {
            "Authorization": f"Bearer {self.whisper_api_key}"
        }
        with open(audio_path, "rb") as audio_file:
            files = {"file": audio_file}
            data = {"model": "whisper-1"}
            response = requests.post("https://api.openai.com/v1/audio/transcriptions", headers=headers, files=files, data=data)

        if response.status_code == 200:
            return response.json().get("text", "")
        else:
            print(f"Whisper API Error: {response.status_code} - {response.text}")
            return f"Error transcribing audio: {response.text}"