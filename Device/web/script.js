// Hàm bật/tắt các khung text
function togglePanel(panelId) {
  const panel = document.getElementById(panelId);
  panel.classList.toggle("hidden");
  // Khi layout thay đổi (ví dụ ẩn panel 1 làm panel 2 rộng ra), tính lại font chữ
  if (panelId === "log-panel") {
    setTimeout(autoFitResultText, 350); // Đợi CSS transition chạy xong mới tính
  }
}

window.onload = function () {
  if (typeof eel !== "undefined") {
    eel.js_ready();
  }
  // Lắng nghe sự kiện resize cửa sổ để tính lại font
  window.addEventListener("resize", autoFitResultText);

  const videoPlayer = document.getElementById("video-player");
  if (videoPlayer) {
    videoPlayer.addEventListener("ended", function () {
      reset_video_screen();
      // Tùy chọn: Xóa text kết quả hiển thị của video cũ (nếu muốn)
      // document.getElementById('result-text').innerText = "Chờ tín hiệu từ máy chủ...";
      // document.getElementById('result-text').classList.add('placeholder-text');
    });
  }
};

// ---------------------------------------------------------
// LOGIC AUTO-RESIZE FONT CHO KẾT QUẢ DỊCH
// ---------------------------------------------------------
function autoFitResultText() {
  const container = document.querySelector(".result-body");
  const textElement = document.getElementById("result-text");

  // Reset về kích thước tối đa mong muốn để đo lường
  let minFontSize = 12; // Cỡ chữ nhỏ nhất (px)
  let maxFontSize = 64; // Cỡ chữ lớn nhất (px)

  // Nếu chưa có chữ hoặc đang là placeholder thì đặt cứng font size nhỏ
  if (
    textElement.classList.contains("placeholder-text") ||
    textElement.innerText.trim() === ""
  ) {
    textElement.style.fontSize = "1.2rem";
    return;
  }

  // Bắt đầu vòng lặp tìm font size tối ưu (Binary Search Pattern)
  let currentSize = maxFontSize;
  textElement.style.fontSize = currentSize + "px";

  // Điều kiện: nếu chiều cao hoặc chiều rộng của chữ vượt quá container
  while (
    (textElement.scrollHeight > container.clientHeight ||
      textElement.scrollWidth > container.clientWidth) &&
    currentSize > minFontSize
  ) {
    currentSize -= 2; // Giảm dần mỗi bước 2px
    textElement.style.fontSize = currentSize + "px";
  }
}

// ---------------------------------------------------------
// CÁC HÀM ĐƯỢC GỌI TỪ PYTHON QUA EEL
// ---------------------------------------------------------

// 1. Cập nhật Terminal
eel.expose(update_log);
function update_log(msg) {
  const logBox = document.getElementById("log-box");

  let htmlMsg = msg;
  if (msg.includes("❌") || msg.includes("⚠️") || msg.includes("Lỗi")) {
    htmlMsg = `<span style="color: #ef4444;">${msg}</span>`;
  } else if (msg.includes("🚀") || msg.includes("Thành công")) {
    htmlMsg = `<span style="color: #3b82f6;">${msg}</span>`;
  }

  logBox.innerHTML += htmlMsg + "<br>";
  logBox.scrollTop = logBox.scrollHeight;

  const maxLines = 100;
  const lines = logBox.innerHTML.split("<br>");
  if (lines.length > maxLines) {
    logBox.innerHTML = lines.slice(lines.length - maxLines).join("<br>");
  }
}

// 2. Cập nhật khung kết quả (CÓ GỌI HÀM RESIZE)
eel.expose(update_result);
function update_result(text) {
  const resultText = document.getElementById("result-text");
  resultText.innerText = text;
  resultText.classList.remove("placeholder-text");

  // Ngay sau khi gắn text mới, gọi hàm tự động ép font size
  autoFitResultText();
}

// 3. Hiển thị luồng Camera
eel.expose(update_video_feed);
function update_video_feed(base64Image) {
  document.getElementById("no-signal").style.display = "none";
  document.getElementById("video-player").style.display = "none";

  const imgElement = document.getElementById("video-feed");
  imgElement.style.display = "block";
  imgElement.src = "data:image/jpeg;base64," + base64Image;
}

// 4. Phát file video
eel.expose(play_video_file);
function play_video_file(videoUrl) {
  document.getElementById("no-signal").style.display = "none";
  document.getElementById("video-feed").style.display = "none";
  document.getElementById("loading-signal").style.display = "none";
  document.getElementById("overlay-text").style.display = "none";

  const videoPlayer = document.getElementById("video-player");
  videoPlayer.style.display = "block";

  // 1. Thêm tham số random để chống bộ nhớ đệm (Cache)
  const cacheBusterUrl = videoUrl + "?t=" + new Date().getTime();
  videoPlayer.src = cacheBusterUrl;

  // 2. Ép trình duyệt load lại meta-data của file
  videoPlayer.load();

  // 3. Bắt lỗi nếu trình duyệt từ chối autoplay
  videoPlayer.play().catch(function (error) {
    console.error("Lỗi phát video:", error);
    // Gửi lỗi ngược lên bảng Terminal để bạn dễ debug
    update_log(
      "⚠️ Lỗi phát video HTML5: Có thể do định dạng Codec không hỗ trợ.",
    );
  });
}

eel.expose(show_video_loading);
function show_video_loading() {
  // Ẩn tất cả các khung khác
  document.getElementById("video-player").style.display = "none";
  document.getElementById("video-feed").style.display = "none";
  document.getElementById("no-signal").style.display = "none";
  document.getElementById("overlay-text").style.display = "none";

  // Hiện khung loading
  document.getElementById("loading-signal").style.display = "block";
}

eel.expose(show_overlay_text);
function show_overlay_text(text) {
  document.getElementById("video-player").style.display = "none";
  document.getElementById("video-feed").style.display = "none";
  document.getElementById("no-signal").style.display = "none";
  document.getElementById("loading-signal").style.display = "none";

  const overlay = document.getElementById("overlay-text");
  if (text === "" || text === null) {
    overlay.style.display = "none"; // Ẩn đi nếu truyền chuỗi rỗng
  } else {
    overlay.innerText = text;
    overlay.style.display = "block"; // Bật lên nếu có chữ
  }
}

eel.expose(reset_video_screen);
function reset_video_screen() {
  // Ẩn luồng video file và camera
  document.getElementById("video-player").style.display = "none";
  document.getElementById("video-feed").style.display = "none";
  document.getElementById("loading-signal").style.display = "none";
  document.getElementById("overlay-text").style.display = "none";

  // Bật lại màn hình "MÁY ẢNH ĐANG TẮT" (Mặc định)
  document.getElementById("no-signal").style.display = "block";
}

eel.expose(close_window);
function close_window() {
  window.close(); // Lệnh chuẩn của trình duyệt để đóng cửa sổ
}

// 5. Reset toàn bộ giao diện về trạng thái ban đầu
eel.expose(reset_ui_completely);
function reset_ui_completely() {
  // Reset màn hình video về màu đen kèm dòng chữ "CAMERA IS OFF"
  reset_video_screen();

  // Dọn dẹp sạch sẽ khung Terminal (Log)
  const logBox = document.getElementById("log-box");
  if (logBox) {
    logBox.innerHTML = "";
  }

  // Trả khung kết quả dịch về chữ mặc định
  const resultText = document.getElementById("result-text");
  if (resultText) {
    resultText.innerText = "Waiting for signal...";
    resultText.classList.add("placeholder-text");
  }

  // Trả font chữ về kích thước ban đầu
  autoFitResultText();
}
