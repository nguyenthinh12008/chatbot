import os
import shutil
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# Thư mục chứa tài liệu đầu vào cho RAG
DATA_PATH = "data"

# Thư mục lưu vector database Chroma
CHROMA_DIR = "chroma_db"

# Model LLM dùng để trả lời
LLM_MODEL = "llama3.1:8b"

# Model embedding dùng để biến text thành vector
EMBED_MODEL = "nomic-embed-text"


def load_docs(folder: str):
    docs = []

    # Nếu thư mục chưa tồn tại thì tạo mới
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)
        return docs

    # Duyệt qua từng file trong thư mục data
    for fn in os.listdir(folder):
        path = os.path.join(folder, fn)

        # Nếu là file PDF thì dùng PyPDFLoader
        if fn.lower().endswith(".pdf"):
            docs.extend(PyPDFLoader(path).load())

        # Nếu là file txt hoặc md thì dùng TextLoader
        elif fn.lower().endswith((".txt", ".md")):
            docs.extend(TextLoader(path, encoding="utf-8").load())

    return docs


def build_vectorstore(force_rebuild: bool = False):
    # Khởi tạo embedding model
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    # Nếu muốn build lại hoàn toàn thì xóa chroma_db cũ
    if force_rebuild and os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)

    # Nếu đã có ChromaDB rồi thì load lại để chạy nhanh hơn
    if os.path.exists(CHROMA_DIR) and os.listdir(CHROMA_DIR):
        print("Đang load ChromaDB cũ...")
        return Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings
        )

    # Nếu chưa có DB thì đọc tài liệu từ thư mục data
    docs = load_docs(DATA_PATH)

    # Nếu không có tài liệu nào thì báo lỗi
    if not docs:
        raise RuntimeError(
            f"Không thấy tài liệu trong thư mục '{DATA_PATH}'. Hãy bỏ file .pdf/.txt/.md vào đó."
        )

    print(f"Đã load {len(docs)} tài liệu từ thư mục '{DATA_PATH}'.")

    # Chia tài liệu thành các đoạn nhỏ để embedding hiệu quả hơn
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(docs)
    print(f"Đã tách thành {len(chunks)} chunks.")

    # Tạo ChromaDB từ các chunks
    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )

    print("Đã tạo ChromaDB mới.")
    return vs


def format_docs(docs):
    # Ghép nội dung các document lại thành 1 chuỗi context lớn
    return "\n\n".join(d.page_content for d in docs)


def main():
    # Đổi thành True nếu muốn xóa DB cũ và tạo lại từ đầu
    vs = build_vectorstore(force_rebuild=False)

    # Retriever lấy ra 8 đoạn liên quan nhất
    retriever = vs.as_retriever(search_kwargs={"k": 8})

    # Khởi tạo model ngôn ngữ để trả lời
    llm = ChatOllama(model=LLM_MODEL)

    # Tạo prompt cho hệ thống RAGQ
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
            "- Nếu hỏi định nghĩa (ví dụ: deck là gì, truck là gì) -> chỉ trả lời định nghĩa trong 1-2 câu.\n"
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

    # Tạo chuỗi RAG:
    # câu hỏi -> retriever lấy context -> prompt -> LLM trả lời
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )

    print("Tôi đã sẵn sàng tư vấn bạn cần mua gì, 'exit' để thoát.\n")

    while True:
        q = input("Bạn: ").strip()

        if q.lower() in {"exit", "quit"}:
            break

        # Gọi RAG để sinh câu trả lời
        ans = rag_chain.invoke(q)

        print(f"Bot: {ans.content}\n")


if __name__ == "__main__":
    main()