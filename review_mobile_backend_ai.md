# Rà soát Mobile, Backend và AI — 11/10/2026

Phạm vi: đọc mã nguồn Android tại `D:/UET/Project/Mobile`, Spring tại `D:/UET/Project/AgriTech/argitech` và FastAPI tại `D:/UET/Project/AI`; đối chiếu API đang chạy ở cổng 2507 và 8000; tái hiện các lỗi AI bằng mã nguồn với dữ liệu tài liệu hiện có.

Luồng thực tế: Android gọi Spring cho tài khoản, sản phẩm, giỏ hàng, đơn hàng; gọi thẳng FastAPI cho ảnh, giá, mô tả, chatbot và lịch sử chatbot. Spring gọi FastAPI để tóm tắt đánh giá. Chat giữa người mua/người bán dùng Firebase riêng.

## Ưu tiên cao

### 1. AI chưa xác thực người dùng và quyền sở hữu phiên chat

- Vị trí: `main.py:433`, `main.py:461`, `main.py:484`, `main.py:490`, `main.py:496`; `Mobile/.../di/NetworkModule.kt:130`.
- Client AI không gắn token; FastAPI không có kiểm tra xác thực. `user_id` và `session_id` do client tự gửi. API GET/DELETE lịch sử chỉ tra theo session ID; upload kiến thức cũng không có quyền quản trị.
- Đã thử GET một session không tồn tại, không gửi thông tin đăng nhập: nhận HTTP 200. Không đọc hoặc xóa lịch sử của tài khoản thật. Mã nguồn xác nhận không có kiểm tra chủ phiên.
- Hậu quả: người biết session ID có thể đọc/xóa lịch sử hoặc ghi nội dung vào phiên; người truy cập được cổng AI có thể nạp tài liệu.
- Chỉnh: xác thực token, suy ra user từ token; kiểm tra quyền sở hữu session; giới hạn upload kiến thức cho quản trị. Có thể đặt AI sau Spring/gateway hoặc xác thực riêng ở FastAPI. Chặn truy cập cổng nội bộ nếu chỉ dành cho server gọi.

### 2. Thanh toán VNPay chưa hoàn thành và trạng thái UNPAID bị coi như PENDING

- Vị trí: `Backend/.../order/OrderService.kt:221`, `order/dto/OrderDto.kt:36`; `order/OrderController.kt:86`, `order/OrderController.kt:106`; `Mobile/.../ui/AppNavigation.kt:419`, `ui/order/OrderViewModel.kt:125`.
- Checkout VNPay tạo `UNPAID`, nhưng enum không có trạng thái này. Khi chuyển trạng thái, lỗi parse bị bắt và mặc định thành `PENDING`, nên người bán có thể xác nhận một đơn chưa thanh toán.
- Mobile thấy `vnp_ResponseCode=00` rồi gọi `mark-as-paid`; endpoint này luôn trả 403. ViewModel chỉ xử lý thành công, nên lỗi này không có phản hồi đầy đủ trên UI. Không thấy endpoint IPN/callback xác minh giao dịch trong mã nguồn hoặc API đang chạy.
- Endpoint tạo URL thanh toán lấy đơn bằng ID mà không kiểm tra đơn thuộc người đang đăng nhập và không kiểm tra trạng thái.
- Chỉnh: bổ sung mô hình trạng thái thanh toán, không đổi trạng thái không hợp lệ thành PENDING; kiểm tra chủ đơn; xác nhận kết quả tại server có kiểm tra chữ ký, số tiền, mã giao dịch và chống xử lý lặp. Trong lúc chưa triển khai đầy đủ, khóa lựa chọn VNPay trên UI. Không mở lại cơ chế client tự đánh dấu đã trả tiền.

### 3. Đặt hàng đồng thời chưa bảo vệ tồn kho

- Vị trí: `Backend/.../order/OrderService.kt:44`, `:61`, `:114`, `:244`, `:349`; `product/Product.kt`; `product/ProductRepository.kt`.
- Checkout kiểm tra tồn rồi trừ bằng read-modify-save. Entity không có `@Version`; khóa hiện có chỉ dùng cho luồng báo cáo sản phẩm, không dùng cho checkout. Hủy đơn cũng cộng tồn theo cách tương tự.
- Hậu quả: hai giao dịch có thể cùng vượt qua kiểm tra tồn, bán vượt kho hoặc ghi đè cập nhật tồn. `@Transactional` hiện tại không tự giải quyết việc này.
- Chỉnh: khóa các sản phẩm theo thứ tự ổn định trong giao dịch, hoặc UPDATE có điều kiện tồn đủ và kiểm tra số dòng cập nhật; bảo vệ trạng thái đơn để hủy chỉ hoàn tồn một lần.
- Đây là phát hiện từ mã nguồn; chưa chạy giao dịch đồng thời trên dữ liệu thật.

### 4. API tạo sản phẩm và giỏ hàng thiếu kiểm tra đầu vào tại server

- Vị trí: `Backend/.../product/ProductService.kt:21`, `product/dto/ProductDto.kt:3`, `config/SecurityConfig.kt:38`; `cart/CartService.kt:29`, `:38`.
- Tạo sản phẩm chỉ tìm user rồi lưu: không kiểm tra vai trò người bán, giá dương, tồn không âm, tên không trống hay danh mục hợp lệ. SecurityConfig chỉ yêu cầu đăng nhập với POST sản phẩm.
- Add-to-cart chỉ kiểm tra lượng vừa thêm so với kho, không kiểm tra tổng `existingItem.quantity + request.quantity`, không loại lượng âm/0 tại nhánh thêm.
- Chỉnh: xác thực vai trò theo nghiệp vụ; validation server cho giá/tồn/số lượng và các trường bắt buộc; kiểm tra tổng số lượng sau khi cộng. Checkout đã có kiểm tra lượng dương nhưng không thay thế validation của các API trước đó.

### 5. Docker image AI có thể chứa cấu hình bí mật và dữ liệu phiên chat

- Vị trí: `dockerfile:21` (`COPY . .`); workspace có `.env`, `chat_history.db`, các thư mục môi trường Python; không có `.dockerignore`.
- `.gitignore` không loại file khỏi Docker build context. Với cấu hình hiện tại, build copy cả `.env`, dữ liệu chat và các thư mục không cần thiết vào image.
- Chỉnh: thêm `.dockerignore`; inject biến môi trường ở runtime; chỉ copy mã, tài liệu và model cần thiết. Kiểm tra lại image đã build trước khi đưa lên registry.

### 6. Refresh token cũ vẫn dùng được sau khi cấp token mới

- Vị trí: `Backend/.../user/AuthService.kt:126`, `:147`, `:181`.
- Refresh phát hành token mới nhưng không thu hồi token refresh đã dùng hoặc quản lý một phiên có thể thu hồi toàn bộ. Logout chỉ blacklist cặp token được gửi.
- Hậu quả: token refresh cũ còn hạn có thể tiếp tục tạo phiên mới, kể cả khi cặp mới đã logout.
- Chỉnh: lưu phiên/JTI, xoay refresh token một lần, thu hồi token cũ và xử lý phát hiện tái sử dụng; có cơ chế thu hồi phiên khi đổi/reset mật khẩu.

## Ưu tiên cho chất lượng chatbot và trải nghiệm

### 7. Sản phẩm ghi rõ trong câu hỏi chưa được đối chiếu với sản phẩm trên màn hình

- Vị trí: `main.py:439`, `rag_pipeline.py:1040`, hàm `_rag_answer_topic`.
- Đã tái hiện: truyền `product_name=Cam ngọt`, hỏi `100g tôm sú có bao nhiêu calo?` với context cam; nhánh trả lời trực tiếp trả `38 kcal` của cam.
- Chỉnh: nhận diện tên thực phẩm trong câu hỏi trước retrieval; nếu khác sản phẩm hiện tại, chuyển đúng context hoặc hỏi xác nhận. Nếu có nhiều thực phẩm, tách ý hoặc hỏi rõ. Không để tên màn hình âm thầm ghi đè tên trong câu hỏi.

### 8. Fallback kiến thức chung chưa bao phủ câu hỏi ngoài nhóm chủ đề

- Vị trí: `rag_pipeline.py:1052`, `:1058`.
- Với câu không được phân loại, `has_topic` chỉ kiểm tra context có rỗng không. Context có nội dung gần nghĩa chưa có nghĩa là trả lời được câu hỏi.
- Đã kiểm tra kế hoạch xử lý `Cam có tốt cho sức khỏe không?` với context cam: `general=False`, dù không có chủ đề phù hợp. Model đi vào prompt chỉ dùng tài liệu; fallback không được bật cho thông tin thiếu ở nhánh này.
- Chỉnh: đánh giá mức phù hợp/đủ thông tin đối với câu hỏi, thay vì chỉ kiểm tra context không rỗng; chỉ dùng fallback cho ý còn thiếu. Tiếp tục bảo vệ số liệu dinh dưỡng khỏi việc tự đoán.

### 9. Mobile gắn nhãn cẩm nang cho cả câu trả lời tham khảo

- Vị trí: `Mobile/.../ui/dashboard/AiViewModel.kt:52`, `:150`.
- Mọi câu bot được gắn `Cẩm nang Nông sản` khi tải lịch sử hoặc `Dữ liệu đối chiếu cẩm nang sản phẩm` khi stream xong, kể cả phần dùng kiến thức chung.
- Chỉnh: có metadata kiểu trả lời từ AI hoặc đổi nhãn thành tên trợ lý trung tính. Không cần hiện nguồn/link; chỉ cần tránh khẳng định đã đối chiếu tài liệu cho nội dung ngoài tài liệu.

### 10. Nạp lịch sử có thể ghi đè cuộc chat đang stream

- Vị trí: `Mobile/.../ui/dashboard/AiViewModel.kt:38`, `:43`; `ui/chat/AiChatScreen.kt:297`.
- Nút refresh vẫn bấm được khi đang stream; `initSession()` khởi động job nạp lịch sử rồi thay toàn bộ messages, không hủy/đối chiếu job cũ. Người dùng cũng có thể gửi trong lúc history chưa tải xong.
- Hậu quả: lịch sử trả về muộn có thể xóa placeholder/câu mới trên màn hình; stream sau đó không còn message để nối. User ID được chụp lúc tạo ViewModel và dùng `guest` nếu Firebase đăng nhập chưa thành công.
- Chỉnh: quản lý job history/stream; khóa gửi khi đang nạp lịch sử; kiểm tra session trước mỗi cập nhật; disable refresh khi stream hoặc hủy stream có chủ đích. Dùng danh tính đăng nhập ổn định thay vì guest cho user đã đăng nhập app.

### 11. Lịch sử chat AI chưa được persist trong Docker Compose

- Vị trí: `main.py:99`; `docker-compose.yml` chỉ mount `./chroma_db:/app/chroma_db`.
- ChatDatabase ghi `/app/chat_history.db`, nằm trong writable layer của container. Restart cùng container vẫn giữ dữ liệu; recreate/rebuild container có thể mất các cập nhật và trở về DB được copy vào image.
- Chỉnh: dùng volume/thư mục data cho SQLite, chuyển đường dẫn qua config; loại DB khỏi image; có backup phù hợp.

### 12. Stream vẫn có đoạn bị giữ tới hết dòng và lỗi chưa có giao thức báo đầy đủ

- Vị trí: `rag_pipeline.py:1114`; `main.py:461`; `Mobile/.../data/repository/AiRepository.kt`.
- Bộ lọc bỏ nguồn đang buffer từng dòng để tránh lọt citation qua các token. Với câu trả lời một đoạn không xuống dòng, mobile chỉ nhận nội dung khi model kết thúc đoạn. Đây là đánh đổi của cách lọc hiện tại.
- Nhánh model có tài liệu còn ném exception ra generator; sau khi HTTP headers đã gửi, client có thể nhận lỗi kết nối/đoạn dở thay vì lỗi nghiệp vụ rõ ràng. Cặp user/assistant chỉ được lưu cuối lượt, nên lỗi có thể khiến lịch sử khác UI.
- Chỉnh: chỉ buffer khi đầu dòng có khả năng là nguồn, xử lý phần văn bản thường ngay; nếu nâng cấp giao thức, dùng event token/done/error để mobile phân biệt câu hoàn chỉnh và câu bị ngắt. Lưu trạng thái lượt chat rõ ràng.

## Các chỉnh sửa bổ sung có bằng chứng

- **Upload trả mã lỗi sai:** `main.py:523` bắt cả `HTTPException(400)` rồi đổi thành 500. Đã thử file đuôi `.invalid`, nhận 500; không nạp dữ liệu vào kho. Re-raise HTTPException trước nhánh bắt lỗi chung, thêm giới hạn dung lượng. Bộ chunker hiện cần Markdown `#`/`##`, nên chấp nhận PDF/DOCX/TXT không đồng nghĩa mọi file đó đều nạp được nội dung; cần báo lỗi rõ nếu không tạo được chunk.
- **Giá dùng dữ liệu cũ:** `PricePrediction/market_prices.csv` có 6.565 dòng, 65 tên sản phẩm, ngày cuối `2026-08-09` — cách ngày rà soát 63 ngày. `main.py:391` dùng ngày hiện tại cùng giá gần nhất mà không kiểm tra độ cũ. Thêm ngưỡng độ cũ hoặc chuyển sang nguồn giá mới; giữ `data_date` trên UI. Đây là kiểm tra độ mới dữ liệu, không đánh giá độ chính xác dự báo.
- **BANK_TRANSFER thành COD:** `Mobile/.../ui/cart/CheckOutScreen.kt:240` gửi `VNPAY` nếu chọn VNPay, mọi lựa chọn khác gửi COD, trong khi UI có BANK_TRANSFER. Triển khai rõ phương thức chuyển khoản hoặc ẩn lựa chọn đó.
- **Log chứa dữ liệu đăng nhập:** `Mobile/.../di/NetworkModule.kt:43` bật BODY không phụ thuộc build. Login/refresh request và response có mật khẩu/token. Chỉ bật log phù hợp khi debug, che dữ liệu nhạy cảm và tắt BODY ở release. SharedPreferences lưu token cũng chưa bị loại khỏi backup rules.
- **DTO mô tả lệch contract:** AI trả `success`, Android `GenerateDescriptionResponse` khai báo `status: String`. Luồng stream hiện không dùng DTO này, nên không phải lỗi của luồng stream đang hoạt động; cần sửa trước khi dùng API mô tả JSON.
- **Tóm tắt review có nguy cơ ghi đè cập nhật sản phẩm:** job tải cả Product rồi save lại entity sau khi AI trả, không có versioning. Tồn kho/các trường khác có thể đã được cập nhật giữa hai thao tác. Cập nhật riêng `aiPros/aiCons` và kiểm soát phiên bản. Queue summary hữu hạn cũng cần xử lý rejection để API không báo thất bại sau khi review đã commit.
- **Firestore ghi tin và metadata phòng hai lần riêng:** `Mobile/.../data/repository/ChatRepository.kt` gọi `messageRef.set()` rồi `roomRef.set()`. Lần hai lỗi thì tin đã tồn tại nhưng UI nhận failure, dễ gửi trùng. Dùng write batch/transaction và ID tin ổn định cho retry. Firestore rules/indexes không có trong repo đã rà; chưa xác minh cấu hình thực tế trên Firebase.

## Kiểm chứng và giới hạn

- Bộ unit test AI hiện có: 42 bài đã qua trong lượt chỉnh chatbot gần nhất. Các phép tái hiện bổ sung trong lượt rà soát dùng AST/mocks, không khởi động model hay ghi lịch sử thật.
- AI và Spring đang trả OpenAPI ở localhost:8000 và localhost:2507. Xác nhận API lịch sử không yêu cầu đăng nhập bằng session giả; xác nhận upload sai đuôi trả 500.
- Có kết quả test backend lưu từ 09/10/2026: OrderServiceTest 12 bài, UserServiceTest 8 bài, failures/errors đều 0. Đây là kết quả đã lưu, không phải lần chạy mới.
- Chưa build/chạy Android trên thiết bị, chưa chạy lại Gradle backend, chưa thực hiện thanh toán/đặt hàng thật, chưa kiểm thử đồng thời DB hoặc Firebase rules. Những phát hiện đó dựa trên đường đi mã nguồn, không được trình bày như kết quả giao dịch thực tế.
- Thứ tự đề xuất: quyền truy cập AI → trạng thái/thanh toán VNPay → tồn kho và validation server → kiểm tra tên thực phẩm/fallback → trạng thái chat mobile → lưu dữ liệu và vận hành.
