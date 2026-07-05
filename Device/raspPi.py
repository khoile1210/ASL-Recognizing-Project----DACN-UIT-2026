import cv2
import os
import time
import asyncio
import websockets
import struct
import json
import sys
import numpy as np
import shutil
import eel
import threading
import base64
import speech_recognition as sr
from gpiozero import Button, Device
from gtts import gTTS
import pygame
import platform
import io

SERVER_IP = " " 

SERVER_PORT = 8000

WS_STREAM_URL = f"ws://{SERVER_IP}:{SERVER_PORT}/ws/stream"
WS_CONTROL_URL = f"ws://{SERVER_IP}:{SERVER_PORT}/ws/control"

WEB_DIR = 'web'
os.makedirs(WEB_DIR, exist_ok=True)
TEMP_VIDEO_DIR = os.path.join(WEB_DIR, 'videos')
os.makedirs(TEMP_VIDEO_DIR, exist_ok=True)
TEMP_VIDEO_FILE = os.path.join(TEMP_VIDEO_DIR, 'sign_interpretation.webm')
VIDEO_FROM_WEB_FILE = os.path.join('videos', 'sign_interpretation.webm')

TEMP_AUDIO_DIR = os.path.join(WEB_DIR, 'audios')
os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)
TEMP_AUDIO_FILE = os.path.join(TEMP_AUDIO_DIR, 'speech.mp3')


is_running = True
is_sending = False 
eel_ready = False
init_progress = 0

loop = None

frame_count = 0
start_time = 0

control_queue = asyncio.Queue()
packet_queue = asyncio.Queue(maxsize=1000)

buttons = []

pygame.mixer.init()

def safe_logging(msg):
    if not eel_ready: return
    try:
        eel.update_log(msg)
    except: pass
    print(msg)

def reset_temp_directories():
    safe_logging(">>> [Hệ thống] Đang tiến hành dọn dẹp các tệp tin cũ...")
    for directory in [TEMP_VIDEO_DIR, TEMP_AUDIO_DIR]:
        if os.path.exists(directory):
            try:
                shutil.rmtree(directory)
                safe_logging(f"  -> Cleaned: {directory}")
            except Exception as e:
                safe_logging(f"  -> Unable to clean: {directory}: {e}")
        os.makedirs(directory, exist_ok=True)
    safe_logging(">>> [Hệ thống] Dọn dẹp hoàn tất! Đã sẵn sàng lưu dữ liệu mới.\n")

is_simulation = (platform.system() == 'Windows' or 'microsoft' in platform.uname().release.lower())
if is_simulation:
    print("⚙️ [Button Simulation] [1]->[GPIO 17], [2]->[GPIO 27], [3]->[GPIO 22] ...")
    from gpiozero.pins.mock import MockFactory
    from pynput import keyboard
    
    # Ép thư viện gpiozero sử dụng chân ảo trong RAM
    Device.pin_factory = MockFactory()

    def on_press(key):
        try:
            # Map phím 1, 2, 3 vào các chân GPIO 17, 27, 22 (drive_low = bấm nút)
            if key == keyboard.Key.space:
                Device.pin_factory.pin(17).drive_low()
            elif key.char == '2':
                Device.pin_factory.pin(27).drive_low()
            elif key.char == '3':
                Device.pin_factory.pin(22).drive_low()
            elif key.char == '4': 
                Device.pin_factory.pin(23).drive_low()
        except AttributeError:
            pass

    def on_release(key):
        try:
            # Nhả phím thì trả điện áp về HIGH
            if key == keyboard.Key.space:
                Device.pin_factory.pin(17).drive_high()
            elif key.char == '2':
                Device.pin_factory.pin(27).drive_high()
            elif key.char == '3':
                Device.pin_factory.pin(22).drive_high()
            elif key.char == '4': 
                Device.pin_factory.pin(23).drive_high()
        except AttributeError:
            pass

    # Chạy luồng lắng nghe bàn phím ngầm
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
else:
    print("⚙️ [Hardware Mode] Đang sử dụng phần cứng GPIO của Raspberry Pi.")
# ==============================================================================


# ─── LUỒNG 1: LẮNG NGHE TOÀN BỘ PHẢN HỒI KẾT QUẢ TỪ CỔNG CONTROL ĐỘC LẬP ───
async def receive_control_results_worker(ws_control):
    try:
        async for message in ws_control:
            if isinstance(message, str):
                data = json.loads(message)
                msg_type = data.get("type")
                current_time = int(time.time() * 1000)
                
                if msg_type == "word_result":
                    ts = data.get('pi_ts')
                    rtt = current_time - ts
                    pro = data.get('processing_time')

                    safe_logging(f"🤟 [Từ đơn] -> {data.get('text')} {data.get('conf')*100:.1f}%)| TS: {ts}ms RTT: {rtt}ms PRO: {pro}ms")                    
                   
                    # npy_filename = f"{data.get('text')}-{data.get('pi_ts')}"
                    # npy_path = os.path.join(NPY_FRAME_DIR, npy_filename)
                    # np.save(npy_path, data.get('npy'))
                elif msg_type == "t5_translation":
                    first_time = data.get('first_ts')
                    last_time = data.get('last_ts')
                    rtt = current_time - first_time
                    wait =  current_time - last_time
                    duration = last_time - first_time
                    avg_pro = (data.get('total_pro_time')/data.get('total_str_len'))

                    safe_logging("\n" + "="*60)
                    safe_logging(f"Glosses String: {data.get('gloss_str')}")
                    safe_logging(f" English Sentence: {data.get('text')}")
                    safe_logging(f" FRIST_TIME: {first_time} LAST_TIME: {last_time}")
                    safe_logging(f"RTT: {rtt}ms WAIT: {wait}ms DUR: {duration}ms AVG_PRO: {avg_pro:.2f}ms")
                    safe_logging("="*60 + "\n")

                    translated_sentence = data.get('text')
                    try:
                        eel.update_result(translated_sentence)
                    except: pass
                    loop.run_in_executor(None, speak_text, translated_sentence)
                elif msg_type == "video_meta":
                    safe_logging("\n" + "="*60)
                    safe_logging(f"🎬 [VIDEO] Size: {data.get('video_size')} bytes...")
                    safe_logging(f"🎬 [VIDEO] TS: {data.get('ts')}ms PROCESSING_TIME: {data.get('pro_time'):.2f}ms")
                    safe_logging(f"🎬 [VIDEO] Gloss String: {data.get('gloss_str')}")
                    safe_logging("="*60 + "\n")

                elif msg_type == "error":
                    safe_logging(f"\n⚠️ [Cloud Error]: {data.get('text')}\n")
                    try:
                        eel.show_overlay_text(f"[Cloud Error]: {data.get('text')}")
                    except: pass
            elif isinstance(message, bytes):
                safe_logging(f"💾 [VIDEO] Received!\n")
                with open(TEMP_VIDEO_FILE, "wb") as f:
                    f.write(message)
                safe_logging(f"💾 [VIDEO] Saved at: {TEMP_VIDEO_FILE}\n")
                if eel_ready:
                    try:
                        eel.play_video_file(VIDEO_FROM_WEB_FILE)
                        safe_logging("▶️ [VIDEO]Playing...")
                    except Exception as e:
                        safe_logging(f"[VIDEO] Playing Error: {e}")
                
    except websockets.exceptions.ConnectionClosed as e:
        safe_logging(f"\n>>>> [PI] CONTROL THREAD CLOSED: {e}")
    except Exception as e:
        safe_logging(f"\n>>>> [PI] CONTROL THREAD ERROR: {e}")

def setup_gpio_buttons():
    global init_progress
    safe_logging("⚙️ [Pi] Initiated ")
    btn_sign = Button(17, pull_up=True, bounce_time=0.2) #Chân 11
    btn_voice = Button(27, pull_up=True, bounce_time=0.2) #Chân 13
    btn_replay = Button(22, pull_up=True, bounce_time=0.2) #Chân 15
    btn_reset = Button(23, pull_up=True, bounce_time=0.2) #Chân 16
    def on_button_pressed(button_name):
        if init_progress < 5: return #Khởi động xong toàn bộ các worker
        if button_name == "btn_voice": 
            safe_logging(f"🔘 [Button] Pressed: {button_name} -> Action: SPEECH_INPUT")
            loop.call_soon_threadsafe(control_queue.put_nowait, "SPEECH_INPUT")
        elif button_name == "btn_sign":
            if is_sending: 
                safe_logging(f"🔘 [Button] Pressed: {button_name} -> Action: END_SESSION")
                loop.call_soon_threadsafe(control_queue.put_nowait, "END_SESSION")
            else: 
                safe_logging(f"🔘 [Button] Pressed {button_name} -> Action: START_SESSION")
                loop.call_soon_threadsafe(control_queue.put_nowait, "START_SESSION")
        elif button_name == "btn_replay":
            if eel_ready:
                    try:
                        eel.play_video_file(VIDEO_FROM_WEB_FILE)
                        safe_logging("▶️ [VIDEO]Playing...")
                    except Exception as e:
                        safe_logging(f"[VIDEO] Playing Error: {e}")
        elif button_name == "btn_reset": # BỔ SUNG LOGIC KHI BẤM NÚT RESET
            safe_logging(f"🔘 [Button] Pressed: {button_name} -> Action: RESET_UI")
            loop.call_soon_threadsafe(control_queue.put_nowait, "RESET_UI")

    btn_sign.when_pressed = lambda: on_button_pressed("btn_sign")
    btn_voice.when_pressed = lambda: on_button_pressed("btn_voice")
    btn_replay.when_pressed = lambda: on_button_pressed("btn_replay")
    btn_reset.when_pressed = lambda: on_button_pressed("btn_reset")

    # Lưu vào danh sách toàn cục
    buttons.extend([btn_sign, btn_voice, btn_replay, btn_reset])
    safe_logging("✅ [BUTTONS] INITIATE BUTTONS SUCCESSFULLY ! (GPIO 17, 27, 22, 23)")


def speak_text(text):
    if not text or text.strip() == "" or text == "Empty gloss chain.":
        return
        
    try:
        safe_logging(f"🔊 [SPEAKER] START SPEAKING: '{text}'...")
        
        # 1. Gọi Google API để lấy file âm thanh (Tiếng Anh)
        tts = gTTS(text=text, lang='en')
        
        # 2. Lưu file âm thanh tạm thời vào thư mục web
        # tts.save(TEMP_AUDIO_FILE)
        mp3_fp = io.BytesIO()
        tts.write_to_fp(mp3_fp) # Ghi dữ liệu âm thanh vào RAM
        mp3_fp.seek(0)          # Tua băng về vị trí 0 để chuẩn bị phát
        
        # 3. Bắt pygame nhả file cũ (nếu có) và phát luồng dữ liệu mới từ RAM
        pygame.mixer.music.stop() 
        try:
            pygame.mixer.music.unload() # Giải phóng bộ nhớ (áp dụng cho Pygame bản mới)
        except AttributeError:
            pass

        # 3. Nạp và phát âm thanh bằng pygame
        #pygame.mixer.music.load(TEMP_AUDIO_FILE)
        pygame.mixer.music.load(mp3_fp)
        pygame.mixer.music.play()
        
        safe_logging("🎶 [SPEAKER] Playing Audio...")
        
    except Exception as e:
        safe_logging(f"❌ [SPEAKER] ERROR: {e}")

def record_from_mic():
    recognizer = sr.Recognizer()
    # Điều chỉnh độ nhạy mic (có thể thay đổi device_index nếu Pi có nhiều mic)
    # with sr.Microphone(device_index=2) as source:
    try:
        source = sr.Microphone() if is_simulation else sr.Microphone(device_index=2)
    except Exception:
        source = sr.Microphone()

    with source:
        safe_logging("🎙️ [Microphone] Adjusting for ambient noise.. (0.5s)")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        
        safe_logging("🟢 [Microphone] Listening...")
        try:
            # Lắng nghe tối đa 5 giây cho đến khi bắt đầu nói, thu tối đa 10 giây
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
            
            safe_logging("⏳ Recognizig Voice by Google API...")
            # Dùng tiếng Anh (en-US) vì hệ thống T5 của bạn dịch từ Tiếng Anh
            text = recognizer.recognize_google(audio, language="en-US")
            return text
            
        except sr.WaitTimeoutError:
            safe_logging("⚠️ [Microphone] Timeout, Listened nothing!!!")
            return None
        except sr.UnknownValueError:
            safe_logging("⚠️ [Microphone] Cannot recognize!!!")
            return None
        except sr.RequestError as e:
            safe_logging(f"❌ [Microphone] Request Error: {e}")
            return None
        except Exception as e:
            safe_logging(f"❌ [Microphone] Hardware Error: {e}")
            return None

# ─── LUỒNG 2: XỬ LÝ ĐIỀU KHIỂN PHÍM VÀ BẮN TIN NHẮN ĐIỀU HƯỚNG LÊN CỔNG CONTROL ───
async def control_worker(ws_control):
    global is_sending, start_time, frame_count, init_progress
    init_progress += 1
    while True:
        action = await control_queue.get()
        if action == "START_SESSION":
            is_sending = True
            cmd = json.dumps({"action": "start_session", "total_frames": frame_count})
            await ws_control.send(cmd)
            safe_logging("\n🚀 >>> [Pi] Start sending frames to server...")
            start_time = time.time()
            frame_count = 0
            
        elif action == "END_SESSION":
            is_sending = False 
            cmd = json.dumps({"action": "end_session"})
            await ws_control.send(cmd)
            safe_logging("\n🏁 >>> [Pi] Stop Sending, Waiting for sentence from cloud...")

            total_time = time.time() - start_time
            start_time = 0
            fps = frame_count / total_time if total_time > 0 else 0
            safe_logging(f"\n[Camera] Total time: {total_time:.1f}s | Send: {frame_count} frames | FPS: {fps:.1f}")
            frame_count = 0
            eel.update_result("Waiting for response...")
            eel.reset_video_screen()

        elif action == "SPEECH_INPUT":
            old_state = is_sending
            is_sending = False
            speech_text = await loop.run_in_executor(None, record_from_mic)
            is_sending = old_state
            
            if speech_text:
                safe_logging(f"✅ [Microphone] Recognized Sentence: '{speech_text}'")
                cmd = json.dumps({"action": "speech_text", "text": speech_text, 'ts': int(time.time() * 1000)})
                await ws_control.send(cmd)
                safe_logging(f"⏳ [Microphone] Sent sentence to Cloud...\n")
                try:
                    eel.update_result(f"{speech_text}")
                except: pass
                try:
                    eel.show_video_loading()
                except Exception as e:
                    pass
            else:
                safe_logging("⏹️ [Microphone] Canceled.\n")
            safe_logging("="*40 + "\n")

        elif action == "RESET_UI":
            is_sending = False
            
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass
            if eel_ready:
                try:
                    eel.reset_ui_completely()
                except Exception:
                    pass
                    
            safe_logging("\n🔄 >>> [Pi] Hệ thống đã được Reset về trạng thái ban đầu!")
            control_queue.task_done()
            continue

        control_queue.task_done()


# ─── LUỒNG 3: BỐC TÁCH MẮT CAM GỬI BINARY KHÔNG ĐIỀU KIỆN LÊN CỔNG STREAM ───
async def capture_worker(camera):
    global frame_count, init_progress
    safe_logging(">>>> [Camera] Camera working...")
    init_progress += 1
    while is_running:
        if is_sending:
            ret, frame = camera.read()
            if not ret: continue
            _, jpeg_bytes = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
            packet = struct.pack("!q", int(time.time() * 1000)) + jpeg_bytes.tobytes()
            if eel_ready:
                frame_b64 = base64.b64encode(jpeg_bytes).decode('utf-8')
                try:
                    eel.update_video_feed(frame_b64)
                except Exception as e:
                    pass 
            if packet_queue.full(): packet_queue.get_nowait()
            packet_queue.put_nowait(packet)
            frame_count += 1
            await asyncio.sleep(0.001) 
        else:
            await asyncio.sleep(0.1)

# 2. Worker gửi ảnh chạy độc lập
async def send_worker(ws_stream):
    global init_progress
    safe_logging(">>>> [Send WORKER] Initiated...")
    init_progress += 1
    while is_running:
        packet = await packet_queue.get() # Chờ packet từ queue
        try:
            await ws_stream.send(packet)
        except Exception as e:
            safe_logging(f"[Send WORKER] Error: {e}")
            break
        finally:
            packet_queue.task_done()

async def main():
    global is_running, frame_count, start_time, loop, init_progress

    loop = asyncio.get_running_loop()
    setup_gpio_buttons()

    camera = cv2.VideoCapture(0, cv2.CAP_V4L2) if os.name != 'nt' else cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc('M', 'J', 'P', 'G'))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 320)
    camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  
    camera.set(cv2.CAP_PROP_EXPOSURE, -4)

    if not camera.isOpened():
        safe_logging("❌ [MAIN] Camera is not opened")
        return

    safe_logging("=" * 60)
    safe_logging("    Press Button [1]: Start/Stop Sign-to-Text (Stream Frames to Cloud)")
    safe_logging("    Press Button [2]: Start Text-to-Sign (Recognize Voice)")
    safe_logging("    Press Button [3]: Replay Latest Video")
    safe_logging("    Press Button [4]: Reset Interface")
    safe_logging("=" * 60)

    try:
        safe_logging(f">>>> [NETWORK] Connecting to Cloud Server: {SERVER_IP}...")
        async with websockets.connect(WS_STREAM_URL, ping_interval=20, ping_timeout=20, max_size=None) as ws_stream, \
                   websockets.connect(WS_CONTROL_URL, ping_interval=20, ping_timeout=20, max_size=None) as ws_control:
                   
            safe_logging(">>>> [NETWORK] Successfully connect to Cloud Server")
            init_progress += 1

            await asyncio.gather(
            receive_control_results_worker(ws_control),
            control_worker(ws_control),
            capture_worker(camera),
            send_worker(ws_stream)
        )

    except Exception as e:
        safe_logging(f"\n❌ [NETWORK] ERROR: {e}")
    finally:
        camera.release()
        safe_logging("\n>>>> [Pi] Stopping Program...")

if __name__ == "__main__":
    try:
        eel.init('web')
        try: 
            if is_simulation:
                browser_flags = ['--start-maximized', '--disable-http-cache', '--disk-cache-size=1']
                threading.Thread(target=lambda: eel.start('index.html', cmdline_args=browser_flags), daemon=True).start()
            else: 

                browser_flags = [
                    '--kiosk',                  # Chạy toàn màn hình
                    '--disable-http-cache',     # Tắt bộ nhớ đệm HTTP
                    '--disk-cache-size=1',      # Ép dung lượng cache ổ đĩa về mức tối thiểu (1 byte)
                    '--incognito'               # Chạy chế độ ẩn danh (tự động xóa mọi thứ khi đóng)
                ]
                threading.Thread(target=lambda: eel.start('index.html', cmdline_args=browser_flags), daemon=True).start()
        except Exception as e:
            threading.Thread(target=lambda: eel.start('index.html', size=(800, 600)), daemon=True).start()
            print(f"[EEL: {e}]")
        time.sleep(2)
        eel_ready = True
        safe_logging("[EEL] Initiated Successfully")
        init_progress += 1
    except Exception as e:
        print(f"\n[EEL] ERROR: {e}")
    try:
        reset_temp_directories()
    except:
        pass

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        safe_logging("\n👋 Stop program actively!")
        print("\nClossing Program and UI...")
        
        try:
            eel.close_window() 
            time.sleep(0.5)
        except Exception:
            pass 
        
        sys.exit(0)