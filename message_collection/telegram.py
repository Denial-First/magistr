from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    MessageHandler,
    ContextTypes,
    filters,
)


class TelegramBotHandler:
    def __init__(self, bot_token, chat_id, message_list):
        self.__bot_token = bot_token
        self.__chat_id = chat_id
        self.message_list = message_list
        self.app = None

    async def start(self):
        self.app = ApplicationBuilder().token(self.__bot_token).build()

        self.app.add_handler(MessageHandler(
            filters.ALL & filters.Chat(chat_id=self.__chat_id),
            self.__handle_message
        ))

        await self.app.initialize()
        diagnostics_result = await self.__bot_diagnostics()
        if diagnostics_result:
            print(f"Error starting bot: {diagnostics_result}")
            return diagnostics_result

        await self.app.start()
        print(f"[BOT] Listening to chat ID: {self.__chat_id}")
        await self.app.updater.start_polling(drop_pending_updates=True)

    # async def manual_polling(self):
    #     await self.app.updater.start_polling()

    async def __handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if update.message and update.message.text:
            print(update.message.text)
            self.message_list.append(update.message.text)

    async def __bot_diagnostics(self):
        me = await self.app.bot.get_me()
        try:
            chat = await self.app.bot.get_chat(self.__chat_id)
        except:
            return 'Bot is not in chat'
        try:
            admins = await self.app.bot.get_chat_administrators(self.__chat_id)
            if me.id not in [admin.user.id for admin in admins]:
                return 'Bot is not admin in this chat'
        except:
            return 'Error while checking admins list'
        return None

    async def stop(self):
        try:
            await self.app.updater.stop()
        except:
            print("[BOT] Updater is not running")
        try:
            await self.app.stop()
        except:
            print("[BOT] App does not poll")
        try:
            await self.app.shutdown()
        except:
            print('[BOT] App is not started')
        print("[BOT] Bot stopped.")

    def get_participants(self):
        count = self.app.bot.get_chat_member_count(self.__chat_id)
        return count