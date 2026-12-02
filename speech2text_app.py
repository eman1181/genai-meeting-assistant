import torch
from transformers import pipeline
import gradio as gr
from transformers.utils import logging as hf_logging
import warnings
hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore")
#Function to transcribe audio using OpenAI Whisper model
def transcript_audio(audio_file):
    pipe = pipeline(
        "automatic-speech-recognition",
        model = "openai/whisper-tiny.en",
    )
    result = pipe(audio_file, return_timestamps=True)["text"]
    return result

#set up gradio interface
audio_input = gr.Audio(sources="upload", type="filepath")
output_text= gr.Textbox()

iface = gr.Interface(fn = transcript_audio,
                     inputs = audio_input, outputs=output_text,
                     title="Audio Transcription App",
                     description = "Upload the audio file")

iface.launch(server_name="0.0.0.0",server_port=7860)
