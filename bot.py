import os
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, filters, ContextTypes
import os
from pydub import AudioSegment
from faster_whisper import WhisperModel

# --- CONFIG ---
load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
FFMPEG_BIN = os.getenv("FFMPEG_BIN")

# --- FFmpeg PATH (for pydub) ---
AudioSegment.converter = FFMPEG_BIN

# --- Model ---
print("Start...")
model = WhisperModel("large-v3", device="cuda")


def thinking_wrapper(handler):
    async def wrapped(update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not update.message:
            return
        if not update.message.voice and not update.message.video_note:
            return

        thinking_msg = await context.bot.send_message(
            chat_id=update.effective_chat.id,
            text="🤔 Думаю...",
            reply_to_message_id=update.message.message_id,
        )

        try:
            text = await handler(update, context)
        finally:
            await context.bot.delete_message(
                chat_id=update.effective_chat.id,
                message_id=thinking_msg.message_id,
            )

        await context.bot.send_message(
            chat_id=update.effective_chat.id,
            text=text,
            reply_to_message_id=update.message.message_id,
        )

    return wrapped


# --- VOICE HANDLER ---
@thinking_wrapper
async def voice_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> str:
    voice = update.message.voice
    file_id = voice.file_id
    file = await context.bot.get_file(file_id)
    file_path = f"{file_id}.ogg"
    await file.download_to_drive(file_path)

    mp3_path = f"{file_id}.mp3"
    audio = AudioSegment.from_ogg(file_path)
    audio.export(mp3_path, format="mp3")

    segments, _ = model.transcribe(mp3_path, language="uk")
    text = " ".join(s.text for s in segments)

    os.remove(file_path)
    if mp3_path != file_path:
        os.remove(mp3_path)

    return text


# --- VIDEO NOTES HANDLER ---
@thinking_wrapper
async def video_note_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> str:
    video_note = update.message.video_note
    file_id = video_note.file_id
    file = await context.bot.get_file(file_id)

    video_path = f"{file_id}.mp4"
    await file.download_to_drive(video_path)

    mp3_path = f"{file_id}.mp3"
    audio = AudioSegment.from_file(video_path, format="mp4")
    audio.export(mp3_path, format="mp3")

    segments, _ = model.transcribe(mp3_path, language="uk")
    text = " ".join(s.text for s in segments)

    os.remove(video_path)
    os.remove(mp3_path)

    return text


# --- MAIN ---
app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
app.add_handler(MessageHandler(filters.VOICE, voice_handler))
app.add_handler(MessageHandler(filters.VIDEO_NOTE, video_note_handler))


print("Bot is running locally (faster-whisper)...")
app.run_polling()
