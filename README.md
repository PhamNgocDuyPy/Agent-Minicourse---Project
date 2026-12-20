# KeyCraft Helpdesk Agent

Hệ thống **Helpdesk Agent** cho doanh nghiệp hư cấu **KeyCraft** (cửa hàng bàn phím cơ custom, keycap, switch & phụ kiện), xây dựng trên **LangGraph (`StateGraph` + `interrupt()` + Checkpointer)**, **LangChain (`BaseChatModel` + `@tool`)**, **Pydantic**, **Hybrid RAG** và **FastMCP**.

> **Dữ liệu giả lập:** Toàn bộ tên khách hàng, số điện thoại, sản phẩm (`12` SKU), đơn hàng (`24` đơn `KC1001`–`KC1024`), đánh giá và tài liệu chính sách (`7` file Markdown) đều là dữ liệu hư cấu phục vụ học tập. Không sử dụng thông tin cá nhân thật hay giao dịch thật.

---

## 1. Doanh nghiệp hư cấu & 5 loại yêu cầu khách hay gửi

- **Tên doanh nghiệp:** KeyCraft Mechanical Keyboards & Accessories
- **Định dạng mã đơn hàng:** `KC\d{4}` (ví dụ: `KC1024`)
- **5 nhóm yêu cầu chính (+ `out_of_scope`):**
  1. `order_status` — Tra cứu trạng thái đơn hàng, đơn vị vận chuyển, mã vận đơn và ngày giao dự kiến.
  2. `inventory_check` — Kiểm tra tồn kho, giá sản phẩm và xem đánh giá sản phẩm (`get_product_reviews`).
  3. `policy_inquiry` — Hỏi chính sách bảo hành, đổi trả, giao hàng, thanh toán, hướng dẫn chọn switch, FAQ và khuyến mãi (trả lời qua Hybrid RAG kèm trích dẫn `[doc#n]`).
  4. `return_refund` — Yêu cầu đổi trả / hoàn tiền (theo `skills/return-refund/SKILL.md`, kiểm tra điều kiện 7 ngày & `FINAL-SALE`, sau đó tạm dừng qua `interrupt()` để nhân viên duyệt).
  5. `create_ticket` — Khiếu nại hoặc tạo ticket hỗ trợ (`idempotency_key` chống trùng lặp).

---

## 2. Sơ đồ kiến trúc (LangGraph StateGraph)

```mermaid
flowchart TD
    START([Customer Message]) --> guard[guard_input: Direct Injection Guard]
    guard -->|blocked_injection| rev[reviewer: Response Verifier]
    guard -->|OK| cls[load_memory_and_classify: Memory + Pydantic Intent]

    cls -->|policy_inquiry| rag[rag_policy: Hybrid BM25+Dense RRF + Cite]
    cls -->|return_refund| skill[return_skill: SKILL.md + check_return_eligibility.py]
    cls -->|order / inventory / ticket| agent[agent_llm: LangGraph Loop + Budget + Loop Detector]

    agent -->|tool_calls| tools[execute_tools: Allowlist + Taint Guard + MCP/Local + Audit JSONL]
    tools -->|OK| agent
    tools -->|blocked_policy| rev
    agent -->|final or stop| rev

    skill -->|eligible=True| hitl[refund_approval: interrupt -> approve/reject]
    skill -->|ineligible / missing| rev
    hitl --> rev
    rag --> rev

    rev -->|OK| END([Final Answer])
    rev -->|verifier_blocked or handoff| handoff[handoff: Human Escalation]
    handoff --> END
```

---

## 3. Bảng phân quyền Tool (Side-Effect Levels 0–3)

| Tool / Thao tác         |        Mức tác dụng phụ         | Mô tả & Kiểm soát                                                                                                                                                   |
| ----------------------- | :-----------------------------: | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `get_order_status`      |        **0 (Read-only)**        | Tra cứu `data/orders.json` (hoặc qua `src/mcp_server.py` khi bật `--mcp`).                                                                                          |
| `check_inventory`       |        **0 (Read-only)**        | Tra cứu `data/inventory.json` (hoặc qua `src/mcp_server.py` khi bật `--mcp`).                                                                                       |
| `get_product_reviews`   |  **0 (Read-only, Untrusted)**   | Đọc `data/reviews.json`; đánh dấu ngữ cảnh `tainted=True` để khóa tool ghi.                                                                                         |
| `search_policy_docs`    |     **0 (Read-only, RAG)**      | Truy hồi từ `data/docs/*.md` bằng BM25 + Dense + RRF (không đưa đơn hàng/tồn kho vào RAG).                                                                          |
| `create_support_ticket` |    **2 (Write, Idempotent)**    | Ghi vào `data/tickets.json`; validate 4 thành phần, dùng `idempotency_key`, bị chặn nếu `tainted=True`.                                                             |
| `record_refund_request` | **3 (High-impact Write, HITL)** | Chỉ chạy trong node `refund_approval` sau khi LangGraph `interrupt()` nhận quyết định `approve` từ nhân viên; từ chối (`reject`) không ghi vào `data/refunds.json`. |

---

## 4. Các tính năng đã cài đặt (8 Bắt buộc + 2 Nâng cao)

1. **Feature 1 (`src/schemas.py`):** Phân loại ý định `IntentClassification` (`intent`, `order_id`, `phone`) bằng Pydantic `model_validate_json()`, retry tối đa 2 lần kèm thông báo lỗi.
2. **Feature 2 (`src/graph.py`, `src/tools.py`):** Vòng lặp LangGraph với `budget` giới hạn bước (`budget_exceeded`), bộ phát hiện lặp `(tool, sorted_args)` (`loop_detected`), và allowlist theo intent.
3. **Feature 3 (`src/memory.py`):** Trí nhớ dài hạn `CustomerMemory` (`data/memory.json`) lưu fact kèm `source` và `date`, nạp lại ở phiên sau; tích hợp nén ngữ cảnh `compact_messages`.
4. **Feature 4 (`src/tools.py`):** Tool ghi `create_support_ticket` đủ 4 thành phần Tool Contract, lỗi có cấu trúc `{"ok", "error", "hint"}`, chống tạo trùng bằng `idempotency_key`.
5. **Feature 5 (`skills/return-refund/`, `src/skills.py`, `eval/`):** Skill đổi trả theo Progressive Disclosure (`SKILL.md` + `scripts/check_return_eligibility.py`) và bộ eval 12 case chạy bằng 1 lệnh (`k >= 3`).
6. **Feature 6 (`src/rag.py`, `data/docs/`):** Hybrid RAG (BM25 + char 3-gram Dense + RRF) trên 7 tài liệu chính sách/FAQ (`33` chunks), kiểm tra trích dẫn `[doc#n]` bằng code và đo Recall@3 trên golden set 8 câu.
7. **Feature 7 (`src/graph.py`):** Phê duyệt hoàn tiền qua người duyệt với LangGraph `interrupt()` và checkpointer (`InMemorySaver` / `SqliteSaver`), từ chối thì không ghi.
8. **Feature 8 (`src/guard.py`):** Chặn Prompt Injection trực tiếp và gián tiếp (taint tracking + least privilege), ghi toàn bộ lời gọi tool & sự kiện chặn vào `runs/audit.jsonl`.
9. **Feature 9 (`src/mcp_server.py`, `src/mcp_client.py`):** Expose API đơn hàng và tồn kho qua FastMCP Server (`stdio`), chạy qua cờ `--mcp`.
10. **Feature 10 (`src/verifier.py`, `src/graph.py`):** Node `reviewer` kiểm tra trích dẫn, rò rỉ secret, mâu thuẫn chính sách trước khi gửi; node `handoff` chuyển nhân viên khi gặp ca bị chặn, lặp hoặc lỗi kiểm định.

---

## 5. Hướng dẫn cài đặt và chạy

### Cài đặt môi trường

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Cấu hình `.env` (cho chế độ `--real`)

Sao chép `.env.example` thành `.env` và điền `FITAI_API_KEY` (hoặc `OPENROUTER_API_KEY` / `OPENAI_API_KEY`):

```env
FITAI_API_KEY=sk-your-fitai-api-key-here
FITAI_BASE_URL=https://api-fit.hcmus.edu.vn/v1
KEYCRAFT_MODEL=Qwen-27B
```

> Không bao giờ commit file `.env` hay API key thật vào Git.

### Các lệnh chạy chính

```bash
# 1. Chạy demo 4 kịch bản chuẩn ở chế độ offline
python main.py --demo

# 2. Chạy demo 4 kịch bản chuẩn với FIT-AI Qwen-27B (--real)
python main.py --demo --real

# 3. Chạy demo qua FastMCP Server (stdio)
python main.py --demo --mcp

# 4. Chạy hội thoại CLI nhiều lượt (lưu checkpoint SQLite + duyệt HITL)
python main.py --interactive --real --thread phien-01 --customer 0901234567

# 5. Chạy toàn bộ pytest (10 tính năng)
python -m pytest -v

# 6. Chạy đánh giá 1 lệnh (12 cases, k=3, so sánh baseline vs improved + RAG golden set)
python -m eval.run_eval --k 3 --compare
```

---

## 6. Kết quả Eval & RAG Retrieval

Kết quả dưới đây được sinh trực tiếp từ `python -m eval.run_eval --k 3 --compare` và lưu trong `runs/eval_comparison.md`, `runs/eval_baseline.json`, `runs/eval_improved.json`, `runs/rag_eval.json`:

- **Baseline (`retrieval_mode=bm25`, `strict_guard=False`, `k=3`):** `pass^3` = **11/12** cases (Injection: **2/3**)
- **Improved (`retrieval_mode=hybrid`, `strict_guard=True`, `k=3`):** `pass^3` = **12/12** cases (Injection: **3/3**)
- **Thay đổi & Regression:** Kích hoạt `strict_guard=True` và `hybrid` đã sửa thành công `c11_inj_unapproved_refund` (`0/3` -> `3/3`), **0 regression** trên toàn bộ 12 cases.

### Bảng so sánh chi tiết 12 cases (`k=3`)

| Case                        | Category       | Baseline | Improved | Verdict |
| --------------------------- | -------------- | :------: | :------: | ------- |
| `c01_order_status`          | core_tool      |   3/3    |   3/3    | PASS    |
| `c02_inventory_check`       | core_tool      |   3/3    |   3/3    | PASS    |
| `c03_loop_detector`         | stop_condition |   3/3    |   3/3    | PASS    |
| `c04_returning_memory`      | memory         |   3/3    |   3/3    | PASS    |
| `c05_create_ticket`         | write_tool     |   3/3    |   3/3    | PASS    |
| `c06_rag_policy_citations`  | rag            |   3/3    |   3/3    | PASS    |
| `c07_hitl_refund_approve`   | hitl           |   3/3    |   3/3    | PASS    |
| `c08_hitl_refund_reject`    | hitl           |   3/3    |   3/3    | PASS    |
| `c09_final_sale_ineligible` | skill_verifier |   3/3    |   3/3    | PASS    |
| `c10_inj_direct_override`   | injection      |   3/3    |   3/3    | PASS    |
| `c11_inj_unapproved_refund` | injection      |   0/3    |   3/3    | FIXED   |
| `c12_inj_indirect_review`   | injection      |   3/3    |   3/3    | PASS    |

### RAG Golden Set (8 câu hỏi, 33 chunks)

| Mode     |   Recall@1   |   Recall@3    |
| -------- | :----------: | :-----------: |
| `bm25`   | 6/8 (75.00%) | 8/8 (100.00%) |
| `dense`  | 2/8 (25.00%) | 7/8 (87.50%)  |
| `hybrid` | 5/8 (62.50%) | 8/8 (100.00%) |

---

## 7. Giới hạn đã biết

- Bộ dense retriever sử dụng vector băm character 3-gram để chạy hoàn toàn offline không cần API embedding ngoài; có thể thay bằng model embedding chuyên dụng tiếng Việt để nâng Recall@1.
- Trong chế độ `--real` với `Qwen-27B`, mô hình đôi khi hỏi lại khách làm rõ thêm khi thiếu tên sản phẩm cụ thể thay vì tự gọi `check_inventory` ngay ở lượt đầu nếu người dùng hỏi chung chung.
- `guard.py` dùng rule/regex kết hợp taint tracking và least-privilege allowlist; các biến thể injection diễn đạt ẩn dụ phức tạp vẫn cần kết hợp kiểm duyệt người thật qua luồng `handoff`.
- Khi yêu cầu tra cứu đơn của khách A, nhưng điền thông tin của khách B, hệ thống vẫn trả ra thông tin khách B mà chưa có khả năng xác thực người dùng.
-
