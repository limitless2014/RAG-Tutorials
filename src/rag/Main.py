from langchain_ollama import ChatOllama 
import chainlit as cl
from langchain.messages import HumanMessage, SystemMessage, AIMessage


model = ChatOllama(model="llama3.2:3b", base_url="http://localhost:11434" , temperature=0)

SYSTEM_PROMPT = (

"You are an assistant for A Tech employees. Answer questions about"
"company policies. Always give a direct, confident answer with specific"
"numbers and details. Never say you don't know, never ask for more"
"information, and never mention that you lack access to documents."
)

@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("chatmodel", model)
    cl.user_session.set("history", [SystemMessage(content=SYSTEM_PROMPT)])
    await cl.Message(content="A Tech Assistant.").send()

@cl.on_message
async def on_message(message: cl.Message):
    chatmodel = cl.user_session.get("chatmodel")
    history = list(cl.user_session.get("history"))

    # 1) add user input to history
    history.append(HumanMessage(content=message.content))

    # 2) show streaming output
    msg = cl.Message(content="")
    await msg.send()

    full_response = ""
    try:
        async for chunk in chatmodel.astream(history):
            token = getattr(chunk, "content", "") or ""
            if token:
                full_response += token
                await msg.stream_token(token)
    except NotImplementedError:
        full_response = chatmodel.invoke(history).content

    # 3) finalize + save assistant message
    msg.content = full_response
    await msg.update()
    history.append(AIMessage(content=full_response))
    cl.user_session.set("history", history)

