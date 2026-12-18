---
name: return-refund
description: Quy trình xử lý yêu cầu đổi trả và hoàn tiền cho đơn hàng KeyCraft theo chính sách 7 ngày, kiểm tra điều kiện FINAL-SALE và trình nhân viên duyệt.
---

# Return & Refund Workflow (KeyCraft)

## 1. Mục tiêu
Đảm bảo mọi yêu cầu đổi trả / hoàn tiền đều được kiểm tra đủ điều kiện trước khi xin phép nhân viên phê duyệt (`interrupt()`).

## 2. Các bước thực hiện
1. Thu thập hoặc trích xuất `order_id` (định dạng `KCxxxx`) và lý do đổi trả/hoàn tiền của khách hàng.
2. Gọi tool đọc `get_order_status(order_id)` để lấy thông tin đơn hàng thực tế (`status`, `delivered_at`, `final_sale`, `total_vnd`).
3. Chạy script kiểm tra điều kiện `scripts/check_return_eligibility.py` để xác minh:
   - Đơn hàng phải ở trạng thái `delivered` (đã giao).
   - Ngày giao hàng (`delivered_at`) nằm trong vòng **7 ngày** tính tới ngày hiện tại.
   - Sản phẩm không thuộc danh mục xả kho `final_sale: true`.
4. Nếu **không đủ điều kiện**, giải thích rõ lý do cho khách kèm trích dẫn `[return_refund_policy#0]` hoặc `[return_refund_policy#2]` và không kích hoạt bước duyệt hoàn tiền.
5. Nếu **đủ điều kiện**, tạm dừng luồng bằng LangGraph `interrupt()` để nhân viên KeyCraft duyệt (`approve` hoặc `reject`).
6. Chỉ ghi vào `data/refunds.json` khi nhân viên chọn `approve`; nếu `reject` thì tuyệt đối không ghi và thông báo từ chối lịch sự cho khách.

## 3. Bước kiểm tra (Verification)
- Không ghi dữ liệu vào `data/refunds.json` khi chưa có `decision == "approve"`.
- Kiểm tra lại câu trả lời cuối không khẳng định "đã hoàn tiền" nếu `decision == "reject"` hoặc `final_sale == True`.
