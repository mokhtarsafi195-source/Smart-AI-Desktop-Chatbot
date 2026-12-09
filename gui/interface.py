
import customtkinter as ctk
from chatbot_engine import ChatbotEngine


class ChatbotGUI:

    def __init__(self):
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.engine = ChatbotEngine()

        self.root = ctk.CTk()
        self.root.title("Smart AI Desktop Chatbot")
        self.root.geometry("950x700")
        self.root.minsize(750, 550)
        self.root.configure(fg_color="#101827")

        self.create_header()
        self.create_chat_area()
        self.create_input_area()

        self.add_message(
            "Assistant",
            "Hello! I am Smart AI Assistant. "
            "Ask me about Python, AI, NLP or Machine Learning."
        )

        self.root.after(150, self.scroll_to_bottom)

    def create_header(self):

        header = ctk.CTkFrame(
            self.root,
            fg_color="#172438",
            corner_radius=15
        )
        header.pack(fill="x", padx=18, pady=18)

        title = ctk.CTkLabel(
            header,
            text="🤖 Smart AI Assistant",
            font=("Segoe UI", 25, "bold"),
            text_color="#FFFFFF"
        )
        title.pack(side="left", padx=20, pady=18)

        self.status = ctk.CTkLabel(
            header,
            text="● AI Engine Online",
            text_color="#34D399",
            font=("Segoe UI", 12)
        )
        self.status.pack(side="right", padx=20)

    def create_chat_area(self):

        self.chat_area = ctk.CTkScrollableFrame(
            self.root,
            fg_color="#172438",
            corner_radius=15
        )

        self.chat_area.pack(
            fill="both",
            expand=True,
            padx=18,
            pady=(0, 15)
        )

    def create_input_area(self):

        input_frame = ctk.CTkFrame(
            self.root,
            fg_color="transparent"
        )

        input_frame.pack(
            fill="x",
            padx=18,
            pady=(0, 10)
        )

        self.message_input = ctk.CTkEntry(
            input_frame,
            placeholder_text="Type your message here...",
            height=48,
            font=("Segoe UI", 14),
            corner_radius=12
        )

        self.message_input.pack(
            side="left",
            fill="x",
            expand=True,
            padx=(0, 10)
        )

        self.message_input.bind(
            "<Return>",
            lambda event: self.send_message()
        )

        send_button = ctk.CTkButton(
            input_frame,
            text="Send",
            width=100,
            height=48,
            corner_radius=12,
            command=self.send_message
        )

        send_button.pack(side="right")

        clear_button = ctk.CTkButton(
            self.root,
            text="Clear Chat",
            width=110,
            fg_color="#374151",
            hover_color="#4B5563",
            command=self.clear_chat
        )

        clear_button.pack(pady=(0, 12))

    def add_message(self, sender, message, confidence=None):

        is_user = sender == "You"

        bubble_color = "#2563EB" if is_user else "#24364F"
        alignment = "e" if is_user else "w"

        bubble = ctk.CTkFrame(
            self.chat_area,
            fg_color=bubble_color,
            corner_radius=12
        )

        bubble.pack(
            anchor=alignment,
            padx=12,
            pady=7
        )

        sender_label = ctk.CTkLabel(
            bubble,
            text=sender,
            font=("Segoe UI", 11, "bold"),
            text_color="#BFDBFE"
        )

        sender_label.pack(
            anchor="w",
            padx=12,
            pady=(8, 2)
        )

        message_label = ctk.CTkLabel(
            bubble,
            text=message,
            font=("Segoe UI", 14),
            text_color="#FFFFFF",
            wraplength=550,
            justify="left"
        )

        message_label.pack(
            padx=12,
            pady=(2, 10)
        )

        if confidence is not None and not is_user:

            confidence_label = ctk.CTkLabel(
                bubble,
                text=f"Confidence: {confidence:.2%}",
                font=("Segoe UI", 10),
                text_color="#A7F3D0"
            )

            confidence_label.pack(
                anchor="w",
                padx=12,
                pady=(0, 7)
            )

    def scroll_to_bottom(self):

        self.chat_area._parent_canvas.yview_moveto(1.0)

    def send_message(self):

        message = self.message_input.get().strip()

        if not message:
            return

        self.message_input.delete(0, "end")

        # Display user's message without scrolling
        self.add_message("You", message)

        try:
            details = self.engine.get_prediction_details(message)
            response = self.engine.get_response(message)

            # Display AI response
            self.add_message(
                "Assistant",
                response,
                details["confidence"]
            )

        except Exception as error:

            self.add_message(
                "Assistant",
                "Sorry, an error occurred while processing your message."
            )

            print("Chatbot error:", error)

        # Scroll only after the assistant responds
        self.root.after(100, self.scroll_to_bottom)

    def clear_chat(self):

        for widget in self.chat_area.winfo_children():
            widget.destroy()

        self.add_message(
            "Assistant",
            "Chat cleared! How can I help you?"
        )

        self.root.after(100, self.scroll_to_bottom)

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    app = ChatbotGUI()
    app.run()
