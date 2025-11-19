import logging
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, CallbackQueryHandler, ContextTypes, filters
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import os

# ---------- تنظیمات ----------
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")  
HF_TOKEN = os.environ.get("HF_TOKEN")          
TARGET_LANGUAGES = {
    "en": "English",
    "fa": "Persian",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
}

# ---------- مدل ترجمه ----------
model_name = "facebook/nllb-200-distilled-600M"
tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=HF_TOKEN)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name, use_auth_token=HF_TOKEN)

# ---------- لاگ ----------
logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO)

# ---------- دستورات ربات ----------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    keyboard = [[InlineKeyboardButton(name, callback_data=code)] for code, name in TARGET_LANGUAGES.items()]
    reply_markup = InlineKeyboardMarkup(keyboard)
    await update.message.reply_text("زبان هدف ترجمه را انتخاب کن:", reply_markup=reply_markup)

async def button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    context.user_data["target_lang"] = query.data
    await query.edit_message_text(text=f"زبان هدف انتخاب شد: {TARGET_LANGUAGES[query.data]}\nحالا متن را بفرستید.")

async def translate_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    tgt_lang = context.user_data.get("target_lang", "en")  # پیش‌فرض انگلیسی
    # ترجمه با HuggingFace
    inputs = tokenizer(text, return_tensors="pt")
    output = model.generate(**inputs, forced_bos_token_id=tokenizer.lang_code_to_id[tgt_lang])
    translated = tokenizer.decode(output[0], skip_special_tokens=True)
    await update.message.reply_text(translated)

# ---------- main ----------
async def main():
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CallbackQueryHandler(button))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, translate_text))
    await app.run_polling()

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
