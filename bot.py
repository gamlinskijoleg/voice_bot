import os
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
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
model = WhisperModel("medium", device="cpu")


async def thinking_wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE, handler=None) -> str:
    """Send 'thinking...' message while processing."""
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


# --- VOICE HANDLER ---
async def process_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> str:
    voice = update.message.reply_to_message.voice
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
async def process_video_note(update: Update, context: ContextTypes.DEFAULT_TYPE) -> str:
    video_note = update.message.reply_to_message.video_note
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


# --- COMMAND /voice ---
async def voice_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Triggered when user replies with /voice to a message containing voice/video note."""
    if not update.message.reply_to_message:
        await update.message.reply_text("❌ Будь ласка, відповідай на повідомлення з голосом або відео нотаткою.")
        return

    if update.message.reply_to_message.voice:
        await thinking_wrapper(update, context, process_voice)
    elif update.message.reply_to_message.video_note:
        await thinking_wrapper(update, context, process_video_note)
    else:
        await update.message.reply_text("❌ На що ти відповів? Тут немає голосу чи відео нотатки.")


# --- MAIN ---
def main() -> None:
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("voice", voice_command))

    print("Bot is running locally (faster-whisper)...")
    app.run_polling()


if __name__ == "__main__":
    main()
