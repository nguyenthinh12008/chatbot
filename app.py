from fastapi import FastAPI
from pydantic import BaseModel
from rag_chatbot import build_vectorstore, format_docs, LLM_MODEL
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

app = FastAPI()

# Load 1 lần khi app khởi động
vs = build_vectorstore(force_rebuild=False)
retriever = vs.as_retriever(search_kwargs={"k": 8})
llm = ChatOllama(model=LLM_MODEL)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Bạn là trợ lý hỏi đáp sản phẩm dựa trên tài liệu.\n"
        "Chỉ được dùng thông tin trong CONTEXT.\n"
        "Không được tự bịa thêm thông tin.\n"
        "Nếu CONTEXT không có thông tin thì trả lời đúng câu: "
        "'Mình không thấy thông tin trong tài liệu'.\n"
        "\n"
        "Nguyên tắc trả lời:\n"
        "- Trả lời ngắn gọn và đúng trọng tâm.\n"
        "- Không thêm thông tin người dùng không hỏi.\n"
        "- Không giải thích dài dòng.\n"
        "\n"
        "Quy tắc theo loại câu hỏi:\n"
        "- Nếu hỏi định nghĩa -> chỉ trả lời định nghĩa trong 1-2 câu.\n"
        "- Nếu hỏi giá -> chỉ trả lời giá.\n"
        "- Nếu hỏi tồn kho hoặc còn hàng -> trả lời tồn kho và trạng thái còn/hết.\n"
        "- Nếu hỏi danh mục -> chỉ trả lời danh mục.\n"
        "- Nếu hỏi chính sách (giao hàng, đổi trả, thanh toán) -> trả lời đúng chính sách.\n"
        "- Nếu hỏi thông tin đầy đủ sản phẩm -> trả lời theo format:\n"
        "  - Mã sản phẩm\n"
        "  - Tên sản phẩm\n"
        "  - Danh mục\n"
        "  - Giá sản phẩm\n"
        "  - Tồn kho\n"
    ),
    (
        "human",
        "CONTEXT:\n{context}\n\nQUESTION:\n{question}"
    )
])

class AskRequest(BaseModel):
    question: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask(req: AskRequest):
    docs = retriever.invoke(req.question)
    context = format_docs(docs)
    chain = prompt | llm
    result = chain.invoke({
        "context": context,
        "question": req.question
    })
    return {"answer": result.content}